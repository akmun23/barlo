"""Self-contained fixtures for native research integration tests."""
import hashlib
import json

import pytest


@pytest.fixture(scope="module")
def test_native_receipt():
    """Exercise the gate against this test build, not a production release pin."""
    import successor_actor as actor
    import successor_native_canary as canary

    sha = canary._binary_sha()
    receipt = actor.native_receipt_fields(sha)
    digest = hashlib.sha256(json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(canary, "ACTOR_QUALIFICATION", (sha, digest))
        yield receipt
