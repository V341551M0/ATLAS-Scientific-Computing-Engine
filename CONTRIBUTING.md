# Contributing to ATLAS

## Development workflow

1. Inspect the relevant headers, sources, and tests before changing code.
2. Implement focused changes with explicit error handling and numerical justification.
3. Build with warnings enabled and run the full test suite.
4. Update the corresponding documentation and development log.
5. Commit using Conventional Commits (`feat`, `fix`, `refactor`, `test`, `docs`,
   `perf`, `build`, `ci`, `style`, `chore`).

## Code standards

- C++20, no compiler-specific extensions.
- Library code must not depend on the CLI or on PostgreSQL.
- Algorithms must be implemented in-project; external math libraries are only
  permitted for validation and benchmarking.
- Prefer RAII, value semantics, `const` correctness, and explicit ownership.
- Validate inputs at public API boundaries and report clear errors.
- Keep files and functions focused; avoid monolithic translation units.
- New algorithms require unit tests, numerical accuracy tests where relevant,
  and documentation of assumptions and limitations.

## Tests

```bash
cmake --preset dev
cmake --build --preset dev
ctest --preset dev --output-on-failure
```

Database integration tests run only when `ATLAS_TEST_DATABASE_URL` is set.

## Commits

Each commit must represent one coherent unit of real work. Do not create empty,
duplicate, or artificial commits. Record completed work in
`docs/DEVELOPMENT_LOG.md` with the real commit hash.

## License

By contributing you agree that your contributions are licensed under the
Apache License 2.0.
