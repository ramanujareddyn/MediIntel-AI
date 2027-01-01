import unittest

from fastapi.testclient import TestClient

from backend.main import app


class TestRequestLoggingMiddleware(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_request_id_header_is_added(self):
        # /roles should be reachable without auth
        resp = self.client.get("/roles")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("X-Request-ID", resp.headers)
        self.assertTrue(len(resp.headers["X-Request-ID"]) > 0)


if __name__ == "__main__":
    unittest.main()
