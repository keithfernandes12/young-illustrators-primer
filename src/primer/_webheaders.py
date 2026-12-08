"""The response headers every server of `app/` must send, in one place.

Three things serve the same files: `yip-api` (`primer.serving.app`), the demo harness
(`tools/demo/server.py`), and `app/nginx.conf.template`, which is kept for the record. The rules
below are not presentation: **`connect-src 'self'` is the runtime half of the privacy rule**, the
one that makes a font CDN, an analytics beacon or an accidental image hotlink fail in the browser
rather than quietly carry a child's drawing to somebody else. A copy that drifts is a copy that
stops enforcing it.

They had already drifted when this module was written (2026-12-08): the nginx template set
`interest-cohort=()` in `Permissions-Policy` and `tools/demo/server.py` did not. The stricter of
the two is taken here, and `tests/serving/test_webheaders.py` pins the nginx template against this
module so the next divergence fails a test instead of shipping.

The nginx file stays a separate copy on purpose — it is nginx configuration, not Python — which is
why it is pinned rather than generated. That is the same arrangement as the tokeniser copies in
`primer.data.text`, `primer.story.levels` and `primer.safety.policy`.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

#: Self-only, with one exception: a child's drawing arrives as a canvas `data:` URL, so images
#: must allow `data:`. Everything else is `'self'`, and `object-src`, `frame-ancestors` and
#: `base-uri` are closed outright because nothing here needs them and each is an exfiltration or
#: clickjacking route.
CSP: Final[str] = (
    "default-src 'self'; img-src 'self' data:; script-src 'self'; style-src 'self'; "
    "connect-src 'self'; font-src 'self'; media-src 'self'; object-src 'none'; "
    "frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
)

#: The microphone entry is deliberate rather than defensive: read-aloud capture is not built, and
#: until it is, the browser should refuse the permission outright rather than leave it to a prompt
#: a child could accept. `interest-cohort=()` opts out of topic-based ad targeting, which has no
#: place on a screen a five-year-old uses.
PERMISSIONS_POLICY: Final[str] = (
    "camera=(), microphone=(), geolocation=(), interest-cohort=()"
)

#: `no-cache` means "keep a copy but revalidate before using it", not "do not store". There is no
#: build step, so `kid.js` is `kid.js` in every revision; any `max-age` would let a browser pair
#: new HTML with an old module. Revalidation gives a 304 when nothing changed.
CACHE_CONTROL: Final[str] = "no-cache"

#: Everything a server of `app/` sets, as one mapping, so a caller cannot apply three of the five.
SECURITY_HEADERS: Final[Mapping[str, str]] = MappingProxyType({
    "Content-Security-Policy": CSP,
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": PERMISSIONS_POLICY,
    "Cache-Control": CACHE_CONTROL,
})
