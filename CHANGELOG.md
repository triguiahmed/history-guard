# Changelog

All notable changes are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-03

### Added

- `HistoryGuardMiddleware` for `create_agent`, with `repair`, `observe` and `strict` modes.
- `sanitize_messages`, `sanitize_conversation` and `find_violations` for use without an agent.
- Repairs for dangling tool calls, orphaned, duplicate and misplaced tool results,
  invalid tool calls the provider serializers disagree on, blank content, inline system
  messages, and histories that open on an assistant turn.
- Wire-level test oracle built on the real `langchain-anthropic` and `langchain-aws`
  serializers, end-to-end agent tests, and Hypothesis property tests.
- CI on Python 3.10–3.13, the oldest supported `langchain` (1.1.0), and weekly newest releases.
