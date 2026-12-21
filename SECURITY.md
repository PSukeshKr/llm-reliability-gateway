# Security Policy

## Reporting a Vulnerability
If you discover a security vulnerability (for example, auth bypass, SSRF via upstream config, or unintended PII persistence in traces), please open a **private security advisory** on GitHub instead of filing a public issue.

## Scope & Honest Limitations
- **PII redaction and prompt-injection scoring are heuristic defense-in-depth**, not prevention. Do not rely on regex/pattern checks alone as a security boundary against adversarial prompt injection or exfiltration.
- **No secrets in git**: Pass upstream API keys and `GATEWAY_API_KEYS` via environment variables only.
- **Dependency auditing**: CI runs `pip-audit` weekly via Dependabot and on every push (advisory `continue-on-error: true` so transitive CVEs warn without breaking historical builds).
- **Default bind address**: The Python server defaults to `127.0.0.1`. Container configs explicitly bind `0.0.0.0` behind Docker networking.
