from fastapi.testclient import TestClient


def test_test_settings_use_keycloak_rs256(test_settings):
    assert test_settings.jwt_algorithm == "RS256"
    assert test_settings.jwt_issuer == ("http://localhost:8080/realms/nexus-ai")
    assert test_settings.jwt_audience == "nexus-ai-api"
    assert test_settings.jwt_jwks_url.endswith("/protocol/openid-connect/certs")


def test_access_token_contains_authenticated_identity(
    test_settings,
    make_access_token,
):
    from nexus_ai.services.jwt_authentication import JWTAuthenticationService

    service = JWTAuthenticationService(test_settings)
    user = service.authenticate(make_access_token())

    assert str(user.user_id) == "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
    assert user.email == "test@example.com"
    assert user.display_name == "test-user"
    assert not hasattr(user, "organization_id")


def test_create_test_client_uses_configured_settings(create_test_client):
    with create_test_client() as client:
        assert isinstance(client, TestClient)
