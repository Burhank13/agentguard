"""The witness the settings ask for (ANCHOR_TYPE and the ANCHOR_* settings)."""

from agentguard.anchoring.base import Anchor, AnchorError
from agentguard.anchoring.local_file import LocalFileAnchor
from agentguard.anchoring.timestamp import TimestampAnchor, load_certificates
from agentguard.config import Settings


def get_anchor(settings: Settings) -> Anchor | None:
    """The configured witness, or None if anchoring is switched off (ANCHOR_TYPE=none).

    Raises `AnchorError` if the TSA's certificates cannot be read.
    """
    if settings.anchor_type == "none":
        return None
    if settings.anchor_type == "rfc3161":
        if settings.anchor_tsa_certs is None:  # the settings validator already refuses this
            raise AnchorError("ANCHOR_TYPE=rfc3161 needs ANCHOR_TSA_CERTS")
        return TimestampAnchor(
            settings.anchor_tsa_url,
            load_certificates(settings.anchor_tsa_certs),
            settings.anchor_token_file,
        )
    return LocalFileAnchor(settings.anchor_file)
