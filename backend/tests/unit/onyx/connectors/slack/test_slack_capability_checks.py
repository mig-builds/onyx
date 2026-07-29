from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from slack_sdk.errors import SlackApiError

from onyx.configs.constants import DocumentSource
from onyx.connectors.capability_checks.models import (
    CapabilityCheckContext,
    CapabilityCheckStatus,
    CapabilityVerdict,
    CredentialCapability,
    compute_capability_verdicts,
)
from onyx.connectors.capability_checks.registry import get_capability_checks
from onyx.connectors.capability_checks.runner import run_capability_checks
from onyx.connectors.exceptions import (
    ConnectorValidationError,
    CredentialExpiredError,
    CredentialInvalidError,
    InsufficientPermissionsError,
    UnexpectedValidationError,
)
from onyx.connectors.slack.capability_checks import (
    _check_channel_join_scope,
    _check_configured_channels_visible,
    _check_grid_public_channel_scoping,
    _check_grid_workspace_listing,
    _check_message_history_read,
    _check_private_channel_listing,
    _check_private_channel_member_listing,
    _check_public_channel_listing,
    _check_token_auth,
    _check_user_email_visibility,
    _check_user_profile_read,
    build_slack_doc_permission_sync_checks,
    build_slack_indexing_checks,
)

_WEB_CLIENT_PATH = "onyx.connectors.slack.capability_checks.WebClient"

_ALL_INDEXING_SCOPES = (
    "channels:read,channels:history,channels:join,groups:read,groups:history,"
    "users:read,users:read.email"
)


class _FakeSlackResponse:
    """Duck-typed stand-in for ``SlackResponse``: data access plus headers."""

    def __init__(
        self, data: dict[str, Any], headers: dict[str, str] | None = None
    ) -> None:
        self.data = data
        self.headers = headers or {}

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)

    def __getitem__(self, key: str) -> Any:
        return self.data[key]

    def validate(self) -> "_FakeSlackResponse":
        return self


def _slack_error(error: str, needed: str | None = None) -> SlackApiError:
    data: dict[str, Any] = {"ok": False, "error": error}
    if needed is not None:
        data["needed"] = needed
    return SlackApiError("slack api error", _FakeSlackResponse(data))


def _auth_response(
    enterprise_id: str | None = None, scopes: str | None = None
) -> _FakeSlackResponse:
    data: dict[str, Any] = {"ok": True, "url": "https://example.slack.com"}
    if enterprise_id is not None:
        data["enterprise_id"] = enterprise_id
    headers = {"x-oauth-scopes": scopes} if scopes is not None else {}
    return _FakeSlackResponse(data, headers=headers)


def _context(
    credential_json: dict[str, Any] | None = None,
    connector_specific_config: dict[str, Any] | None = None,
) -> CapabilityCheckContext:
    return CapabilityCheckContext(
        source=DocumentSource.SLACK,
        credential_json=(
            {"slack_bot_token": "xoxb-test-token"}
            if credential_json is None
            else credential_json
        ),
        connector_specific_config=connector_specific_config,
    )


def test_token_auth_missing_token() -> None:
    """
    Verifies that an absent ``slack_bot_token`` key is a credential failure.
    """
    # Under test and postcondition.
    with pytest.raises(CredentialInvalidError, match="slack_bot_token"):
        _check_token_auth(_context(credential_json={}))


def test_token_auth_rejects_user_token() -> None:
    """Verifies that non-bot tokens (no ``xoxb-`` prefix) are rejected."""
    # Under test and postcondition.
    with pytest.raises(CredentialInvalidError, match="xoxb"):
        _check_token_auth(_context(credential_json={"slack_bot_token": "xoxp-user"}))


def test_token_auth_maps_invalid_auth_to_expired() -> None:
    """Verifies that ``invalid_auth`` from ``auth.test`` maps to expiry."""
    # Precondition.
    client = MagicMock()
    client.auth_test.side_effect = _slack_error("invalid_auth")

    # Under test and postcondition.
    with patch(_WEB_CLIENT_PATH, return_value=client):
        with pytest.raises(CredentialExpiredError, match="invalid_auth"):
            _check_token_auth(_context())


def test_token_auth_passes_for_valid_bot_token() -> None:
    """Verifies the happy path for token validation."""
    # Precondition.
    client = MagicMock()
    client.auth_test.return_value = _auth_response()

    # Under test and postcondition.
    with patch(_WEB_CLIENT_PATH, return_value=client):
        _check_token_auth(_context())


def test_public_channel_listing_missing_scope() -> None:
    """Verifies the ``channels:read`` probe shape and its failure mapping."""
    # Precondition.
    client = MagicMock()
    client.conversations_list.side_effect = _slack_error(
        "missing_scope", needed="channels:read"
    )

    # Under test and postcondition.
    with patch(_WEB_CLIENT_PATH, return_value=client):
        with pytest.raises(InsufficientPermissionsError, match="channels:read"):
            _check_public_channel_listing(_context())
    client.conversations_list.assert_called_once_with(limit=1, types="public_channel")


def test_private_channel_listing_missing_scope_mentions_silent_skip() -> None:
    """
    Verifies the ``groups:read`` probe explains the silent-fallback hazard.
    """
    # Precondition.
    client = MagicMock()
    client.conversations_list.side_effect = _slack_error(
        "missing_scope", needed="groups:read"
    )

    # Under test and postcondition.
    with patch(_WEB_CLIENT_PATH, return_value=client):
        with pytest.raises(InsufficientPermissionsError, match="silently"):
            _check_private_channel_listing(_context())
    client.conversations_list.assert_called_once_with(limit=1, types="private_channel")


def test_message_history_prefers_member_channel() -> None:
    """Verifies the history probe targets a channel the bot is a member of."""
    # Precondition.
    client = MagicMock()
    client.conversations_list.return_value = _FakeSlackResponse(
        {
            "channels": [
                {"id": "C_NOT_MEMBER", "name": "a", "is_member": False},
                {"id": "C_MEMBER", "name": "b", "is_member": True},
            ]
        }
    )
    client.conversations_history.return_value = _FakeSlackResponse({"messages": []})

    # Under test.
    with patch(_WEB_CLIENT_PATH, return_value=client):
        _check_message_history_read(_context())

    # Postcondition.
    client.conversations_history.assert_called_once_with(channel="C_MEMBER", limit=1)


def test_message_history_not_in_channel_counts_as_scope_proof() -> None:
    """Verifies ``not_in_channel`` passes: membership is fixed by auto-join."""
    # Precondition.
    client = MagicMock()
    client.conversations_list.return_value = _FakeSlackResponse(
        {"channels": [{"id": "C1", "name": "a", "is_member": False}]}
    )
    client.conversations_history.side_effect = _slack_error("not_in_channel")

    # Under test and postcondition.
    with patch(_WEB_CLIENT_PATH, return_value=client):
        _check_message_history_read(_context())


def test_message_history_missing_scope() -> None:
    """Verifies a missing history scope is a real failure."""
    # Precondition.
    client = MagicMock()
    client.conversations_list.return_value = _FakeSlackResponse(
        {"channels": [{"id": "C1", "name": "a", "is_member": True}]}
    )
    client.conversations_history.side_effect = _slack_error(
        "missing_scope", needed="channels:history"
    )

    # Under test and postcondition.
    with patch(_WEB_CLIENT_PATH, return_value=client):
        with pytest.raises(InsufficientPermissionsError, match="channels:history"):
            _check_message_history_read(_context())


def test_message_history_no_visible_channels_is_indeterminate() -> None:
    """Verifies an unprobeable workspace maps to a transient outcome."""
    # Precondition.
    client = MagicMock()
    client.conversations_list.return_value = _FakeSlackResponse({"channels": []})

    # Under test and postcondition.
    with patch(_WEB_CLIENT_PATH, return_value=client):
        with pytest.raises(UnexpectedValidationError, match="[Nn]o public channels"):
            _check_message_history_read(_context())


def test_channel_join_scope_present_passes() -> None:
    """Verifies the ``X-OAuth-Scopes`` header check accepts a granted scope."""
    # Precondition.
    client = MagicMock()
    client.auth_test.return_value = _auth_response(scopes=_ALL_INDEXING_SCOPES)

    # Under test and postcondition.
    with patch(_WEB_CLIENT_PATH, return_value=client):
        _check_channel_join_scope(_context())


def test_channel_join_scope_header_is_case_insensitive() -> None:
    """Verifies mixed-case header keys are normalized before lookup."""
    # Precondition.
    client = MagicMock()
    client.auth_test.return_value = _FakeSlackResponse(
        {"ok": True}, headers={"X-OAuth-Scopes": "channels:join"}
    )

    # Under test and postcondition.
    with patch(_WEB_CLIENT_PATH, return_value=client):
        _check_channel_join_scope(_context())


def test_channel_join_scope_missing_fails() -> None:
    """Verifies a missing ``channels:join`` scope is a real failure."""
    # Precondition.
    client = MagicMock()
    client.auth_test.return_value = _auth_response(scopes="channels:read,users:read")

    # Under test and postcondition.
    with patch(_WEB_CLIENT_PATH, return_value=client):
        with pytest.raises(InsufficientPermissionsError, match="channels:join"):
            _check_channel_join_scope(_context())


def test_channel_join_scope_absent_header_is_indeterminate() -> None:
    """Verifies that a missing scopes header cannot fail the credential."""
    # Precondition.
    client = MagicMock()
    client.auth_test.return_value = _auth_response()

    # Under test and postcondition.
    with patch(_WEB_CLIENT_PATH, return_value=client):
        with pytest.raises(UnexpectedValidationError, match="X-OAuth-Scopes"):
            _check_channel_join_scope(_context())


def test_grid_workspace_listing_noop_off_grid() -> None:
    """Verifies non-Grid workspaces skip the ``auth.teams.list`` probe."""
    # Precondition.
    client = MagicMock()
    client.auth_test.return_value = _auth_response()

    # Under test.
    with patch(_WEB_CLIENT_PATH, return_value=client):
        _check_grid_workspace_listing(_context())

    # Postcondition.
    client.auth_teams_list.assert_not_called()


def test_grid_workspace_listing_missing_team_read() -> None:
    """Verifies the Grid ``team:read`` requirement is surfaced."""
    # Precondition.
    client = MagicMock()
    client.auth_test.return_value = _auth_response(enterprise_id="E123")
    client.auth_teams_list.side_effect = _slack_error(
        "missing_scope", needed="team:read"
    )

    # Under test and postcondition.
    with patch(_WEB_CLIENT_PATH, return_value=client):
        with pytest.raises(InsufficientPermissionsError, match="team:read"):
            _check_grid_workspace_listing(_context())


def test_user_profile_read_off_grid_omits_team_id() -> None:
    """Verifies the non-Grid ``users.list`` call shape."""
    # Precondition.
    client = MagicMock()
    client.auth_test.return_value = _auth_response()
    client.users_list.return_value = _FakeSlackResponse({"members": []})

    # Under test.
    with patch(_WEB_CLIENT_PATH, return_value=client):
        _check_user_profile_read(_context())

    # Postcondition.
    client.users_list.assert_called_once_with(limit=1)


def test_user_profile_read_on_grid_passes_team_id() -> None:
    """Verifies Grid installs mirror production and pass a ``team_id``."""
    # Precondition.
    client = MagicMock()
    client.auth_test.return_value = _auth_response(enterprise_id="E123")
    client.auth_teams_list.return_value = _FakeSlackResponse({"teams": [{"id": "T1"}]})
    client.users_list.return_value = _FakeSlackResponse({"members": []})

    # Under test.
    with patch(_WEB_CLIENT_PATH, return_value=client):
        _check_user_profile_read(_context())

    # Postcondition.
    client.users_list.assert_called_once_with(limit=1, team_id="T1")


def test_user_profile_read_missing_scope() -> None:
    """Verifies a missing ``users:read`` scope is a real failure."""
    # Precondition.
    client = MagicMock()
    client.auth_test.return_value = _auth_response()
    client.users_list.side_effect = _slack_error("missing_scope", needed="users:read")

    # Under test and postcondition.
    with patch(_WEB_CLIENT_PATH, return_value=client):
        with pytest.raises(InsufficientPermissionsError, match="users:read"):
            _check_user_profile_read(_context())


def test_email_visibility_passes_when_emails_present() -> None:
    """Verifies the happy path: at least one human member exposes an email."""
    # Precondition.
    client = MagicMock()
    client.auth_test.return_value = _auth_response()
    client.users_list.return_value = _FakeSlackResponse(
        {
            "members": [
                {"id": "B1", "is_bot": True, "deleted": False, "profile": {}},
                {
                    "id": "U1",
                    "is_bot": False,
                    "deleted": False,
                    "profile": {"email": "user@example.com"},
                },
            ]
        }
    )

    # Under test and postcondition.
    with patch(_WEB_CLIENT_PATH, return_value=client):
        _check_user_email_visibility(_context())


def test_email_visibility_fails_when_emails_absent() -> None:
    """Verifies the content-based detection of a missing ``users:read.email``.

    Slack omits email fields rather than raising ``missing_scope``, so the check
    must fail on successful-but-emailless responses.
    """
    # Precondition.
    client = MagicMock()
    client.auth_test.return_value = _auth_response()
    client.users_list.return_value = _FakeSlackResponse(
        {
            "members": [
                {"id": "U1", "is_bot": False, "deleted": False, "profile": {}},
                {"id": "U2", "is_bot": False, "deleted": False, "profile": {}},
            ]
        }
    )

    # Under test and postcondition.
    with patch(_WEB_CLIENT_PATH, return_value=client):
        with pytest.raises(InsufficientPermissionsError, match="users:read.email"):
            _check_user_email_visibility(_context())


def test_email_visibility_indeterminate_without_human_sample() -> None:
    """
    Verifies bots, deleted users, and Slackbot are excluded from the sample.
    """
    # Precondition.
    client = MagicMock()
    client.auth_test.return_value = _auth_response()
    client.users_list.return_value = _FakeSlackResponse(
        {
            "members": [
                {"id": "B1", "is_bot": True, "deleted": False, "profile": {}},
                {"id": "U1", "is_bot": False, "deleted": True, "profile": {}},
                {"id": "USLACKBOT", "is_bot": False, "deleted": False, "profile": {}},
            ]
        }
    )

    # Under test and postcondition.
    with patch(_WEB_CLIENT_PATH, return_value=client):
        with pytest.raises(UnexpectedValidationError, match="human members"):
            _check_user_email_visibility(_context())


def test_email_visibility_missing_users_read_scope() -> None:
    """Verifies a hard ``users.list`` scope failure maps to FAILED semantics."""
    # Precondition.
    client = MagicMock()
    client.auth_test.return_value = _auth_response()
    client.users_list.side_effect = _slack_error("missing_scope", needed="users:read")

    # Under test and postcondition.
    with patch(_WEB_CLIENT_PATH, return_value=client):
        with pytest.raises(InsufficientPermissionsError, match="users:read"):
            _check_user_email_visibility(_context())


def test_private_member_listing_vacuous_pass_without_private_channels() -> None:
    """Verifies a bot in no private channels has nothing to probe."""
    # Precondition.
    client = MagicMock()
    client.conversations_list.return_value = _FakeSlackResponse({"channels": []})

    # Under test.
    with patch(_WEB_CLIENT_PATH, return_value=client):
        _check_private_channel_member_listing(_context())

    # Postcondition.
    client.conversations_members.assert_not_called()


def test_private_member_listing_missing_scope() -> None:
    """Verifies ``conversations.members`` failures surface for perm sync."""
    # Precondition.
    client = MagicMock()
    client.conversations_list.return_value = _FakeSlackResponse(
        {"channels": [{"id": "C_PRIV", "name": "secret"}]}
    )
    client.conversations_members.side_effect = _slack_error(
        "missing_scope", needed="groups:read"
    )

    # Under test and postcondition.
    with patch(_WEB_CLIENT_PATH, return_value=client):
        with pytest.raises(InsufficientPermissionsError, match="groups:read"):
            _check_private_channel_member_listing(_context())
    client.conversations_members.assert_called_once_with(channel="C_PRIV", limit=1)


def test_grid_public_scoping_noop_off_grid() -> None:
    """Verifies the Grid-only check is a no-op off Grid."""
    # Precondition.
    client = MagicMock()
    client.auth_test.return_value = _auth_response()

    # Under test.
    with patch(_WEB_CLIENT_PATH, return_value=client):
        _check_grid_public_channel_scoping(_context())

    # Postcondition.
    client.users_list.assert_not_called()


def test_grid_public_scoping_failure_explains_over_sharing() -> None:
    """Verifies the over-sharing degradation is named on failure."""
    # Precondition.
    client = MagicMock()
    client.auth_test.return_value = _auth_response(enterprise_id="E123")
    client.auth_teams_list.return_value = _FakeSlackResponse({"teams": [{"id": "T1"}]})
    client.users_list.side_effect = _slack_error("missing_scope", needed="users:read")

    # Under test and postcondition.
    with patch(_WEB_CLIENT_PATH, return_value=client):
        with pytest.raises(InsufficientPermissionsError, match="org-wide"):
            _check_grid_public_channel_scoping(_context())


def test_configured_channels_all_visible_passes() -> None:
    """Verifies the config check accepts channels present in the listing."""
    # Precondition.
    client = MagicMock()
    client.auth_test.return_value = _auth_response()
    client.conversations_list.return_value = _FakeSlackResponse(
        {"channels": [{"id": "C1", "name": "general"}]}
    )
    context = _context(connector_specific_config={"channels": ["#general"]})

    # Under test and postcondition.
    # The ``#`` prefix must be stripped, mirroring the connector's ``channels``
    # setter.
    with patch(_WEB_CLIENT_PATH, return_value=client):
        _check_configured_channels_visible(context)


def test_configured_channels_missing_channel_fails() -> None:
    """Verifies invisible configured channels are named in the failure."""
    # Precondition.
    client = MagicMock()
    client.auth_test.return_value = _auth_response()
    client.conversations_list.return_value = _FakeSlackResponse(
        {"channels": [{"id": "C1", "name": "general"}]}
    )
    context = _context(
        connector_specific_config={"channels": ["general", "not-a-channel"]}
    )

    # Under test and postcondition.
    with patch(_WEB_CLIENT_PATH, return_value=client):
        with pytest.raises(ConnectorValidationError, match="not-a-channel"):
            _check_configured_channels_visible(context)


def test_configured_channels_regex_mode_skips_probe() -> None:
    """Verifies regex-mode configs are not existence-checked."""
    # Precondition.
    web_client_cls = MagicMock()
    context = _context(
        connector_specific_config={
            "channels": ["gen.*"],
            "channel_regex_enabled": True,
        }
    )

    # Under test.
    with patch(_WEB_CLIENT_PATH, web_client_cls):
        _check_configured_channels_visible(context)

    # Postcondition.
    web_client_cls.assert_not_called()


def test_check_ids_unique_and_config_less() -> None:
    """Verifies builder metadata: unique ids and credential-only execution."""
    # Precondition.
    checks = build_slack_indexing_checks() + build_slack_doc_permission_sync_checks()

    # Under test and postcondition.
    check_ids = [check.check_id for check in checks]
    assert len(check_ids) == len(set(check_ids)), "Check ids must be unique."
    assert all(not check.requires_connector_instance for check in checks), (
        "Slack checks build their own client from the credential."
    )
    config_requiring = {
        check.check_id for check in checks if check.requires_connector_config
    }
    assert config_requiring == {"slack_configured_channels_visible"}
    optional = {check.check_id for check in checks if not check.required}
    assert optional == {
        "slack_private_channel_listing",
        "slack_user_profile_read",
        "slack_grid_public_channel_scoping",
        # Not required (a fully invited bot works without ``channels:join``),
        # but the warning text demands action in most setups.
        "slack_channel_join_scope",
    }
    assert all(check.remediation for check in checks)
    assert all(check.docs_link for check in checks)


def test_slack_registers_named_indexing_checks() -> None:
    """
    Verifies the registry serves Slack's named INDEXING checks rather than
    synthesizing the ``validate_connector_settings`` fallback.
    """
    # Under test.
    checks = get_capability_checks(DocumentSource.SLACK)

    # Postcondition.
    indexing_ids = {
        check.check_id
        for check in checks
        if check.capability == CredentialCapability.INDEXING
    }
    assert indexing_ids == {check.check_id for check in build_slack_indexing_checks()}
    assert not any(check.is_fallback for check in checks)


def test_full_slack_check_run_happy_path() -> None:
    """Verifies an end-to-end run over all Slack checks with a healthy token."""
    # Precondition.
    # A coherent mock covering every probe call off Grid.
    client = MagicMock()
    client.auth_test.return_value = _auth_response(scopes=_ALL_INDEXING_SCOPES)

    def conversations_list(**kwargs: Any) -> _FakeSlackResponse:
        if kwargs.get("types") == "private_channel":
            return _FakeSlackResponse({"channels": []})
        return _FakeSlackResponse(
            {"channels": [{"id": "C1", "name": "general", "is_member": True}]}
        )

    client.conversations_list.side_effect = conversations_list
    client.conversations_history.return_value = _FakeSlackResponse({"messages": []})
    client.users_list.return_value = _FakeSlackResponse(
        {
            "members": [
                {
                    "id": "U1",
                    "is_bot": False,
                    "deleted": False,
                    "profile": {"email": "user@example.com"},
                }
            ]
        }
    )
    checks = build_slack_indexing_checks() + build_slack_doc_permission_sync_checks()
    # No connector config supplied: the configured-channels check must skip.
    context = _context()

    # Under test.
    with patch(_WEB_CLIENT_PATH, return_value=client):
        results = run_capability_checks(checks, context)

    # Postcondition.
    status_by_id = {result.check_id: result.status for result in results}
    assert (
        status_by_id.pop("slack_configured_channels_visible")
        == CapabilityCheckStatus.SKIPPED
    )
    assert all(
        status == CapabilityCheckStatus.PASSED for status in status_by_id.values()
    ), f"Expected all non-config checks to pass, got {status_by_id}."
    verdicts = compute_capability_verdicts(
        {CredentialCapability.INDEXING, CredentialCapability.DOC_PERMISSION_SYNC},
        results,
    )
    assert verdicts == {
        CredentialCapability.INDEXING: CapabilityVerdict.PASSED,
        CredentialCapability.DOC_PERMISSION_SYNC: CapabilityVerdict.PASSED,
        CredentialCapability.EXTERNAL_GROUP_SYNC: CapabilityVerdict.NOT_APPLICABLE,
    }
