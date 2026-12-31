# Security Policy

## Supported versions

| Version | Supported |
| --- | --- |
| 1.0.x | Yes |
| < 1.0 | No |

## Reporting a vulnerability

Please do **not** report security vulnerabilities through public issues,
discussions or pull requests.

Report them privately through GitHub's
[private vulnerability reporting](https://github.com/ricarcon/invstid/security/advisories/new)
("Report a vulnerability" on the repository's **Security** tab). If that is
unavailable, use the contact page at [rcontre.dev/contact](https://rcontre.dev/contact)
and ask for a private channel. Do not include exploit details in that first message.

Please include:

- a description of the issue and its impact;
- steps to reproduce, or a proof of concept;
- the affected version or commit.

You can expect an acknowledgement within 7 days and an assessment within
30 days. Fixes are released as patch versions and credited in the release
notes unless you prefer otherwise.

## Scope

INVSTID is a local computation library. It makes no network requests and
stores no credentials. Relevant issues include, for example, unsafe handling
of input files (`load_reference_csv`) and vulnerabilities in the project's
build or CI configuration. Incorrect indicator values are bugs, not security
issues; please report them as normal issues.
