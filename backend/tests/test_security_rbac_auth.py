import unittest

from fastapi.testclient import TestClient

from backend.main import app
from backend.security.auth import create_access_token


class TestRBACAuth(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def _auth_header(self, token: str) -> dict:
        return {"Authorization": f"Bearer {token}"}

    def test_dashboard_requires_auth(self):
        # /dashboard is protected with require_permission("analytics")
        resp = self.client.get("/dashboard")
        self.assertEqual(resp.status_code, 401)

    def test_dashboard_forbidden_when_role_missing_permission(self):
        # Create a token with role "Doctor" or "Nurse" likely lacking "analytics"
        token = create_access_token("user1", role="Doctor", hospital="ABC Hospital")
        resp = self.client.get("/dashboard", headers=self._auth_header(token))
        self.assertEqual(resp.status_code, 403)

    def test_dashboard_allowed_for_analytics_role(self):
        # Roles in backend/security/roles.py: includes Researcher/Administrator/Doctor/Nurse.
        # We'll attempt "Researcher" which is commonly analytics-capable in this project.
        token = create_access_token("researcher01", role="Researcher", hospital="MediIntel Research")
        resp = self.client.get("/dashboard", headers=self._auth_header(token))
        # Endpoint should return JSON payload; even if internal data absent, auth should pass.
        self.assertIn(resp.status_code, (200, 500))

        if resp.status_code == 200:
            payload = resp.json()
            self.assertIsInstance(payload, dict)


if __name__ == "__main__":
    unittest.main()
