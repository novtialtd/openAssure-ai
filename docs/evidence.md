# Check signed evidence

Use the `evidence` extra to verify an existing signed record of a model release
on your own computer. You need the record and the issuer's public key.

Install the extra with `python -m pip install "openassureai[evidence]"`. Get the public key
from the issuer through a trusted channel, never from the evidence file itself.
Use your own evidence file, key ID, public key, model ID and version in this example.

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

The check covers the signature, dates, policy results, approvals and internal consistency.
Evidence is valid for at most one hour. To examine an older record, pass `now` with a time
inside its validity period. The check cannot tell whether a release was revoked after signing.
