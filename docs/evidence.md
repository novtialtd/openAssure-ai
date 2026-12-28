# Check signed release evidence

OpenAssure Enterprise signs a record of the policy, reviews and approvals behind a model
release. Anyone can check that record with this package. No enterprise licence is needed.

```python
from pathlib import Path
from openassureai.evidence import verify_bundle

result = verify_bundle(
    Path("evidence.json").read_bytes(),
    trusted_keys={"release-key-1": Path("public-key.pem").read_bytes()},
    expected_model_id="credit-risk",
    expected_model_version="v2",
)
print(result["manifest"])
```

From a copy of this repository, install with `python -m pip install ".[evidence]"`. Get the public key from the issuer through
a trusted channel, never from the evidence file itself.

The check covers the signature, dates, policy results, approvals and internal consistency.
Evidence is valid for at most one hour. To examine an older record, pass `now` with a time
inside its validity period. The check cannot tell whether a release was revoked after signing.
