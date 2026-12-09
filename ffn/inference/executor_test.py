# Copyright 2026 Google Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Tests for FFN executors."""

from concurrent import futures
import threading
from unittest import mock

from absl.testing import absltest
from ffn.inference import executor
from ffn.inference import inference_utils
from ffn.training import model as ffn_model
import jax
import numpy as np


def _make_model_info() -> ffn_model.ModelInfo:
  return ffn_model.ModelInfo(
      deltas=np.array([2, 2, 2]),
      pred_mask_size=np.array([5, 5, 5]),
      input_seed_size=np.array([5, 5, 5]),
      input_image_size=np.array([5, 5, 5]),
  )


class JAXExecutorTest(absltest.TestCase):

  def test_schedule_batch_isolates_host_buffer_from_subsequent_mutation(self):
    iface = executor.ExecutorInterface()
    counters = inference_utils.Counters()
    model_info = _make_model_info()
    exc = executor.JAXExecutor(
        iface,
        model_info,
        apply_fn=lambda data: data[..., :1] + data[..., 1:2],
        counters=counters,
        batch_size=2,
    )

    captured_host_arrays: list[np.ndarray] = []
    real_device_put = jax.device_put

    def _recording_device_put(x, device=None, *args, **kwargs):
      captured_host_arrays.append(x)
      return real_device_put(x, device, *args, **kwargs)

    exc.input_image[0, ..., 0] = 1.0
    exc.input_image[1, ..., 0] = 2.0
    exc.input_seed[0, ..., 0] = 10.0
    exc.input_seed[1, ..., 0] = 20.0

    with (
        mock.patch.object(
            jax, 'device_put', side_effect=_recording_device_put
        ),
        mock.patch.object(exc.tpe, 'submit') as mock_submit,
    ):
      exc._schedule_batch([0, 1], ['logits'])

    self.assertLen(captured_host_arrays, 1)
    mock_submit.assert_called_once()
    host_buf = captured_host_arrays[0]
    self.assertIsInstance(host_buf, np.ndarray)
    self.assertFalse(np.shares_memory(host_buf, exc.input_image))
    self.assertFalse(np.shares_memory(host_buf, exc.input_seed))

    # Simulate _run_executor immediately overwriting the reusable host buffers
    # while an async H2D transfer is still reading `host_buf`.
    exc.input_image[...] = -999.0
    exc.input_seed[...] = -888.0

    np.testing.assert_array_equal(host_buf[0, ..., 0], 1.0)
    np.testing.assert_array_equal(host_buf[1, ..., 0], 2.0)
    np.testing.assert_array_equal(host_buf[0, ..., 1], 10.0)
    np.testing.assert_array_equal(host_buf[1, ..., 1], 20.0)
    exc.tpe.shutdown(wait=True)

  def test_concurrent_clients_receive_uncorrupted_predictions(self):
    iface = executor.ExecutorInterface()
    counters = inference_utils.Counters()
    model_info = _make_model_info()
    exc = executor.JAXExecutor(
        iface,
        model_info,
        apply_fn=lambda data: data[..., :1] * 1000.0 + data[..., 1:2],
        counters=counters,
        batch_size=2,
        expected_clients=4,
    )
    exc.start_server()

    num_clients = 4
    num_steps = 40
    barrier = threading.Barrier(num_clients)

    def _run_client(worker_idx: int) -> None:
      client = exc.get_client(inference_utils.Counters())
      client.start()
      try:
        barrier.wait(timeout=30)
        for step in range(num_steps):
          img_val = float(worker_idx * 100 + step)
          seed_val = float(worker_idx * 10 + (step % 7))
          img = np.full((5, 5, 5), img_val, dtype=np.float32)
          seed = np.full((5, 5, 5), seed_val, dtype=np.float32)
          out = client.predict(seed, img, ['logits'])
          expected = img_val * 1000.0 + seed_val
          np.testing.assert_allclose(
              out['logits'],
              np.full((5, 5, 5, 1), expected, dtype=np.float32),
              rtol=0,
              atol=1e-3,
          )
      finally:
        client.finish()

    try:
      with futures.ThreadPoolExecutor(max_workers=num_clients) as pool:
        futs = [pool.submit(_run_client, i) for i in range(num_clients)]
        for f in futs:
          f.result()
    finally:
      exc.stop_server()
      exc.tpe.shutdown(wait=True)


if __name__ == '__main__':
  absltest.main()
