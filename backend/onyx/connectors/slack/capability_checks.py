"""Capability checks for the Slack connector.

Each check probes one permission assumption the connector makes at indexing or
doc-permission-sync time, using the same API calls production code makes
(``limit=1`` where possible). Checks build a plain ``WebClient`` straight from
the credential, so they run config-less at credential-creation time.

Scope-to-capability mapping (see also the OAuth scope list in
``ee/onyx/server/oauth/slack.py``):

- ``channels:read``    -> INDEXING (public channel listing), DOC_PERMISSION_SYNC
- ``groups:read``      -> INDEXING (private channels; silently skipped without
  it)
- ``channels:history`` / ``groups:history`` -> INDEXING (message reads)
- ``channels:join``    -> INDEXING (self-join public channels)
- ``team:read``        -> INDEXING on Enterprise Grid (workspace enumeration)
- ``users:read``       -> INDEXING (author names; degrades to raw ids)
- ``users:read.email`` -> DOC_PERMISSION_SYNC (member-to-email resolution)
"""

from typing import Any, NoReturn

from slack_sdk import WebClient
from slack_sdk.errors import SlackApiError

from onyx.connectors.capability_checks.models import (
    CapabilityCheck,
    CapabilityCheckContext,
    CredentialCapability,
)
from onyx.connectors.exceptions import (
    ConnectorValidationError,
    CredentialExpiredError,
    CredentialInvalidError,
    InsufficientPermissionsError,
    UnexpectedValidationError,
)
from onyx.connectors.slack.connector import (
    get_channels,
    get_channels_across_teams,
    list_grid_team_ids,
)

_SLACK_DOCS_LINK = (
    "https://docs.onyx.app/admins/connectors/official/slack/slack_indexed"
)

_ADD_SCOPE_REMEDIATION = (
    "Add the `{scope}` bot scope under OAuth & Permissions in the Slack app "
    "settings and reinstall the app to the workspace."
)

# Page size when scanning for a channel to probe message history against; a
# single page is plenty since any public channel works for the probe.
_HISTORY_PROBE_CHANNEL_PAGE_SIZE = 20

# Page size when sampling users for email visibility. Workspaces commonly have
# many bot/deactivated users, so sample enough to nearly always include a human
# member.
_EMAIL_PROBE_PAGE_SIZE = 100


def _build_client(context: CapabilityCheckContext) -> WebClient:
    token = context.credential_json.get("slack_bot_token")
    if not token or not isinstance(token, str):
        raise CredentialInvalidError(
            "Slack credential is missing the `slack_bot_token` field."
        )
    # Deliberately a plain client with the SDK's default timeout: capability
    # checks have no run budget, so no FAST_TIMEOUT-style short timeouts here.
    return WebClient(token=token)


def _raise_for_slack_api_error(
    e: SlackApiError, missing_scope_message: str
) -> NoReturn:
    """Maps a Slack API error onto the validation-exception family.

    ``missing_scope_message`` is the check-specific explanation used when the
    error is ``missing_scope``.
    """
    error = e.response.get("error", "") if e.response is not None else ""
    if error == "missing_scope":
        needed = e.response.get("needed", "")
        message = missing_scope_message
        if needed:
            message += f" (Slack reported the missing scope as `{needed}`.)"
        raise InsufficientPermissionsError(message) from e
    if error in ("invalid_auth", "not_authed"):
        raise CredentialExpiredError(
            f"Invalid or expired Slack bot token ({error})."
        ) from e
    if error == "account_inactive":
        raise CredentialExpiredError(
            f"Slack workspace or bot user is deactivated ({error})."
        ) from e
    if error == "token_revoked":
        raise CredentialExpiredError(
            f"Slack bot token has been revoked ({error})."
        ) from e
    if error == "ratelimited":
        raise UnexpectedValidationError(
            "Slack rate limited the check; re-run the checks in a minute."
        ) from e
    raise UnexpectedValidationError(f"Unexpected Slack error `{error}`.") from e


def _auth_test(client: WebClient) -> Any:
    try:
        return client.auth_test()
    except SlackApiError as e:
        _raise_for_slack_api_error(e, "Slack bot token failed `auth.test`.")


def _first_grid_team_id(client: WebClient) -> str | None:
    """First workspace id of an Enterprise Grid org, or None off-Grid.

    On Grid org installs ``users.list`` requires a ``team_id``, so user-facing
    checks call this to mirror the production call shape.
    """
    auth_response = _auth_test(client)
    if not auth_response.get("enterprise_id"):
        return None
    try:
        teams_response = client.auth_teams_list(limit=1)
    except SlackApiError as e:
        _raise_for_slack_api_error(
            e,
            "On Enterprise Grid, listing users requires enumerating workspaces "
            "first (`auth.teams.list`), which needs the `team:read` scope.",
        )
    teams = teams_response.get("teams") or []
    if not teams:
        raise UnexpectedValidationError(
            "`auth.teams.list` returned no workspaces for this Enterprise Grid org."
        )
    return str(teams[0]["id"])


def _check_token_auth(context: CapabilityCheckContext) -> None:
    token = context.credential_json.get("slack_bot_token")
    if not token or not isinstance(token, str):
        raise CredentialInvalidError(
            "Slack credential is missing the `slack_bot_token` field."
        )
    if not token.startswith("xoxb-"):
        raise CredentialInvalidError(
            "The Slack credential does not look like a bot token (expected an "
            "`xoxb-` prefix). User and app-level tokens cannot join and read "
            "channels the way indexing requires."
        )
    _auth_test(_build_client(context))


def _check_public_channel_listing(context: CapabilityCheckContext) -> None:
    client = _build_client(context)
    try:
        client.conversations_list(limit=1, types="public_channel")
    except SlackApiError as e:
        _raise_for_slack_api_error(
            e,
            "The bot token cannot list public channels (`conversations.list`), "
            "which indexing requires to enumerate what to index.",
        )


def _check_private_channel_listing(context: CapabilityCheckContext) -> None:
    client = _build_client(context)
    try:
        client.conversations_list(limit=1, types="private_channel")
    except SlackApiError as e:
        _raise_for_slack_api_error(
            e,
            "The bot token cannot list private channels. Indexing does NOT "
            "fail on this: it silently falls back to public channels only, so "
            "private channels would be skipped without any error.",
        )


def _check_message_history_read(context: CapabilityCheckContext) -> None:
    client = _build_client(context)
    try:
        listing = client.conversations_list(
            limit=_HISTORY_PROBE_CHANNEL_PAGE_SIZE,
            types="public_channel",
            exclude_archived=True,
        )
    except SlackApiError as e:
        _raise_for_slack_api_error(
            e,
            "The bot token cannot list public channels (`conversations.list`), "
            "which indexing requires to enumerate what to index.",
        )
    channels = listing.get("channels") or []
    if not channels:
        raise UnexpectedValidationError(
            "No public channels are visible to the bot, so message-history "
            "access could not be probed."
        )
    # Prefer a channel the bot is a member of; on a non-member channel the probe
    # still proves the scope because ``not_in_channel`` sorts after
    # ``missing_scope``.
    channel = next(
        (channel for channel in channels if channel.get("is_member")), channels[0]
    )
    try:
        client.conversations_history(channel=channel["id"], limit=1)
    except SlackApiError as e:
        if e.response is not None and e.response.get("error") == "not_in_channel":
            # Membership, not scope: indexing self-joins public channels.
            return
        _raise_for_slack_api_error(
            e,
            "The bot token cannot read channel messages "
            "(`conversations.history`), which is the core indexing operation. "
            "Grant `channels:history` (and `groups:history` if private "
            "channels should be indexed).",
        )


def _check_channel_join_scope(context: CapabilityCheckContext) -> None:
    # Verified via the ``X-OAuth-Scopes`` response header instead of a
    # functional probe: actually calling ``conversations.join`` would join a
    # channel in the customer's workspace as a side effect.
    client = _build_client(context)
    auth_response = _auth_test(client)
    headers = {
        str(key).lower(): value for key, value in (auth_response.headers or {}).items()
    }
    raw_scopes = headers.get("x-oauth-scopes")
    if raw_scopes is None:
        raise UnexpectedValidationError(
            "Slack did not return the `X-OAuth-Scopes` header, so the "
            "`channels:join` scope could not be verified."
        )
    scopes = {scope.strip() for scope in str(raw_scopes).split(",") if scope.strip()}
    if "channels:join" not in scopes:
        raise InsufficientPermissionsError(
            "The bot token lacks the `channels:join` scope, so Onyx cannot "
            "automatically join public channels. This is a warning, but it "
            "usually still requires action: every public channel the bot has "
            "not been invited to WILL fail to index. Either add the "
            "`channels:join` scope and reinstall the app, or manually invite "
            "the bot (`/invite @<bot>`) to every channel that should be "
            "indexed."
        )


def _check_grid_workspace_listing(context: CapabilityCheckContext) -> None:
    client = _build_client(context)
    auth_response = _auth_test(client)
    if not auth_response.get("enterprise_id"):
        # Not an Enterprise Grid org; nothing to verify.
        return
    try:
        client.auth_teams_list(limit=1)
    except SlackApiError as e:
        _raise_for_slack_api_error(
            e,
            "Slack Enterprise Grid org detected, but the bot token cannot list "
            "workspaces (`auth.teams.list`). Channel enumeration is "
            "per-workspace on Grid, so indexing coverage would be incomplete.",
        )


def _check_user_profile_read(context: CapabilityCheckContext) -> None:
    client = _build_client(context)
    team_id = _first_grid_team_id(client)
    kwargs: dict[str, Any] = {"team_id": team_id} if team_id else {}
    try:
        client.users_list(limit=1, **kwargs)
    except SlackApiError as e:
        _raise_for_slack_api_error(
            e,
            "The bot token cannot read user profiles (`users.list`). Indexing "
            "still works, but message authors appear as raw Slack ids instead "
            "of names.",
        )


def _check_configured_channels_visible(context: CapabilityCheckContext) -> None:
    config = context.connector_specific_config or {}
    channels_to_include = config.get("channels")
    if not channels_to_include:
        # No channel filter configured; whatever is visible gets indexed.
        return
    if config.get("channel_regex_enabled"):
        # Regex includes match dynamically; existence cannot be pre-checked.
        return
    client = _build_client(context)
    auth_response = _auth_test(client)
    if auth_response.get("enterprise_id"):
        team_ids = list_grid_team_ids(client)
        all_channels = get_channels_across_teams(client=client, team_ids=team_ids)
    else:
        all_channels = get_channels(client)
    visible_names = {channel["name"] for channel in all_channels}
    configured_names = [str(name).removeprefix("#") for name in channels_to_include]
    missing = sorted(set(configured_names) - visible_names)
    if missing:
        raise ConnectorValidationError(
            f"Configured channels are not visible to the bot: {missing}. Each "
            "may be a typo, an archived channel, or a private channel the bot "
            "has not been invited to (private channels also require the "
            "`groups:read` scope to be listed)."
        )


def _check_user_email_visibility(context: CapabilityCheckContext) -> None:
    client = _build_client(context)
    team_id = _first_grid_team_id(client)
    kwargs: dict[str, Any] = {"team_id": team_id} if team_id else {}
    try:
        response = client.users_list(limit=_EMAIL_PROBE_PAGE_SIZE, **kwargs)
    except SlackApiError as e:
        _raise_for_slack_api_error(
            e,
            "The bot token cannot list users (`users.list`), which permission "
            "sync requires to map Slack members to Onyx users by email.",
        )
    members = response.get("members") or []
    human_members = [
        member
        for member in members
        if not member.get("is_bot")
        and not member.get("deleted")
        and member.get("id") != "USLACKBOT"
    ]
    if not human_members:
        raise UnexpectedValidationError(
            "`users.list` returned no active human members to sample, so email "
            "visibility could not be verified."
        )
    if not any(member.get("profile", {}).get("email") for member in human_members):
        raise InsufficientPermissionsError(
            "`users.list` succeeded but returned no email addresses, so "
            "permission sync cannot map Slack members to Onyx users. This is "
            "how a missing `users:read.email` scope manifests -- Slack omits "
            "the email field instead of raising a scope error."
        )


def _check_private_channel_member_listing(context: CapabilityCheckContext) -> None:
    client = _build_client(context)
    try:
        listing = client.conversations_list(limit=1, types="private_channel")
    except SlackApiError as e:
        _raise_for_slack_api_error(
            e,
            "The bot token cannot list private channels, which permission sync "
            "requires to build per-channel member ACLs.",
        )
    channels = listing.get("channels") or []
    if not channels:
        # The bot is in no private channels; nothing to sync and nothing to
        # probe.
        return
    try:
        client.conversations_members(channel=channels[0]["id"], limit=1)
    except SlackApiError as e:
        _raise_for_slack_api_error(
            e,
            "The bot token cannot list private-channel members "
            "(`conversations.members`), which permission sync requires to "
            "build per-channel member ACLs.",
        )


def _check_grid_public_channel_scoping(context: CapabilityCheckContext) -> None:
    client = _build_client(context)
    auth_response = _auth_test(client)
    if not auth_response.get("enterprise_id"):
        # Off-Grid, public channels are workspace-public by design.
        return
    team_id = _first_grid_team_id(client)
    if team_id is None:
        # Unreachable given the ``enterprise_id`` gate above, but keeps typing
        # honest.
        return
    try:
        client.users_list(limit=1, team_id=team_id)
    except SlackApiError as e:
        _raise_for_slack_api_error(
            e,
            "On Enterprise Grid, per-workspace user listing (`users.list` with "
            "`team_id`) scopes public channels to their workspaces. Without "
            "it, permission sync silently marks every public channel visible "
            "org-wide in Onyx (over-sharing).",
        )


def build_slack_indexing_checks() -> list[CapabilityCheck]:
    """Returns the INDEXING capability checks for Slack."""
    return [
        # Covered by ``validate_connector_settings`` today (its ``auth.test``
        # probe); the ``xoxb-`` prefix rejection is new.
        CapabilityCheck(
            capability=CredentialCapability.INDEXING,
            check_id="slack_token_auth",
            display_name="Bot token is valid",
            run=_check_token_auth,
            requires_connector_instance=False,
            remediation=(
                "Create a bot token (`xoxb-...`) for the Slack app and paste "
                "it into the credential."
            ),
            docs_link=_SLACK_DOCS_LINK,
        ),
        # Covered by ``validate_connector_settings`` today (same
        # ``conversations.list`` limit=1 probe).
        CapabilityCheck(
            capability=CredentialCapability.INDEXING,
            check_id="slack_public_channel_listing",
            display_name="Public channels can be listed",
            run=_check_public_channel_listing,
            requires_connector_instance=False,
            remediation=_ADD_SCOPE_REMEDIATION.format(scope="channels:read"),
            docs_link=_SLACK_DOCS_LINK,
        ),
        # Net-new: not probed by ``validate_connector_settings``.
        CapabilityCheck(
            capability=CredentialCapability.INDEXING,
            check_id="slack_private_channel_listing",
            display_name="Private channels can be listed",
            run=_check_private_channel_listing,
            required=False,
            requires_connector_instance=False,
            remediation=_ADD_SCOPE_REMEDIATION.format(scope="groups:read"),
            docs_link=_SLACK_DOCS_LINK,
        ),
        # Net-new: the legacy validator never probes history scopes, so today
        # this failure only surfaces mid-indexing.
        CapabilityCheck(
            capability=CredentialCapability.INDEXING,
            check_id="slack_message_history_read",
            display_name="Channel messages can be read",
            run=_check_message_history_read,
            requires_connector_instance=False,
            remediation=_ADD_SCOPE_REMEDIATION.format(scope="channels:history"),
            docs_link=_SLACK_DOCS_LINK,
        ),
        # Net-new: not probed by ``validate_connector_settings``.
        CapabilityCheck(
            capability=CredentialCapability.INDEXING,
            check_id="slack_channel_join_scope",
            display_name="Bot can join public channels",
            run=_check_channel_join_scope,
            # Not required: a bot manually invited to every configured channel
            # indexes fine without ``channels:join``, so a failure here does not
            # unconditionally break indexing. It DOES require user action in
            # most setups; the messaging must make that unmissable.
            required=False,
            requires_connector_instance=False,
            remediation=(
                _ADD_SCOPE_REMEDIATION.format(scope="channels:join")
                + " Alternatively, manually invite the bot (`/invite @<bot>`) "
                "to every channel that should be indexed. Do not dismiss this "
                "warning unless the bot is already a member of every such "
                "channel."
            ),
            docs_link=_SLACK_DOCS_LINK,
        ),
        # Covered by ``validate_connector_settings`` today (its
        # ``auth.teams.list`` probe on Grid).
        CapabilityCheck(
            capability=CredentialCapability.INDEXING,
            check_id="slack_grid_workspace_listing",
            display_name="Enterprise Grid workspaces can be listed",
            run=_check_grid_workspace_listing,
            requires_connector_instance=False,
            remediation=_ADD_SCOPE_REMEDIATION.format(scope="team:read"),
            docs_link=_SLACK_DOCS_LINK,
        ),
        # Net-new: not probed by ``validate_connector_settings``.
        CapabilityCheck(
            capability=CredentialCapability.INDEXING,
            check_id="slack_user_profile_read",
            display_name="User profiles can be read",
            run=_check_user_profile_read,
            required=False,
            requires_connector_instance=False,
            remediation=_ADD_SCOPE_REMEDIATION.format(scope="users:read"),
            docs_link=_SLACK_DOCS_LINK,
        ),
        # Existed only as commented-out code in ``validate_connector_settings``
        # (removed as too slow for a synchronous request); resurrected here
        # where slow runs are acceptable.
        CapabilityCheck(
            capability=CredentialCapability.INDEXING,
            check_id="slack_configured_channels_visible",
            display_name="Configured channels are visible to the bot",
            run=_check_configured_channels_visible,
            requires_connector_instance=False,
            requires_connector_config=True,
            remediation=(
                "Fix the channel name, or invite the bot to the private "
                "channel (`/invite @<bot>` in Slack) and grant `groups:read`."
            ),
            docs_link=_SLACK_DOCS_LINK,
        ),
    ]


def build_slack_doc_permission_sync_checks() -> list[CapabilityCheck]:
    """Returns the DOC_PERMISSION_SYNC capability checks for Slack.

    Registered via the EE capability-check hook; defined here so the probe logic
    and remediation text live with the connector. All three checks are net-new
    coverage: Slack has no probe in ``perm_sync_valid.py`` today.
    """
    return [
        CapabilityCheck(
            capability=CredentialCapability.DOC_PERMISSION_SYNC,
            check_id="slack_user_email_visibility",
            display_name="User emails are visible",
            run=_check_user_email_visibility,
            requires_connector_instance=False,
            remediation=(
                _ADD_SCOPE_REMEDIATION.format(scope="users:read.email")
                + " Slack only returns email fields once the app is reinstalled."
            ),
            docs_link=_SLACK_DOCS_LINK,
        ),
        CapabilityCheck(
            capability=CredentialCapability.DOC_PERMISSION_SYNC,
            check_id="slack_private_channel_member_listing",
            display_name="Private-channel members can be listed",
            run=_check_private_channel_member_listing,
            requires_connector_instance=False,
            remediation=_ADD_SCOPE_REMEDIATION.format(scope="groups:read"),
            docs_link=_SLACK_DOCS_LINK,
        ),
        CapabilityCheck(
            capability=CredentialCapability.DOC_PERMISSION_SYNC,
            check_id="slack_grid_public_channel_scoping",
            display_name="Grid public channels can be workspace-scoped",
            run=_check_grid_public_channel_scoping,
            required=False,
            requires_connector_instance=False,
            remediation=(
                _ADD_SCOPE_REMEDIATION.format(scope="users:read")
                + " Also grant `users:read.email` and `team:read` so "
                "per-workspace user lists can be built."
            ),
            docs_link=_SLACK_DOCS_LINK,
        ),
    ]
