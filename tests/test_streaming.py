import unittest

from ai_runtime.inference.streaming import (
    iter_sse_data,
    iter_chat_chunks,
)


class TestStreaming(unittest.TestCase):

    def test_sse_event(self):
        lines = [
            b"data: hello\n",
            b"\n",
        ]

        self.assertEqual(
            list(iter_sse_data(lines)),
            ["hello"],
        )

    def test_heartbeat(self):
        lines = [
            b": ping\n",
            b"\n",
            b"data: hello\n",
            b"\n",
        ]

        self.assertEqual(
            list(iter_sse_data(lines)),
            ["hello"],
        )

    def test_multiline_data(self):
        lines = [
            b"data: first\n",
            b"data: second\n",
            b"\n",
        ]

        self.assertEqual(
            list(iter_sse_data(lines)),
            ["first\nsecond"],
        )

    def test_chat_completion(self):
        lines = [
            b'data: {"choices": []}\n',
            b"\n",
            b"data: [DONE]\n",
            b"\n",
        ]

        self.assertEqual(
            list(iter_chat_chunks(lines)),
            [{"choices": []}],
        )

    def test_unexpected_disconnect(self):
        lines = [
            b'data: {"choices": []}\n',
            b"\n",
        ]

        with self.assertRaises(RuntimeError):
            list(iter_chat_chunks(lines))

    def test_server_error(self):
        lines = [
            b'data: {"error": "Generation failed"}\n',
            b"\n",
        ]

        with self.assertRaises(RuntimeError):
            list(iter_chat_chunks(lines))


if __name__ == "__main__":
    unittest.main()