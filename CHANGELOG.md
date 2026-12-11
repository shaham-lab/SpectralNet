# CHANGELOG

<!-- version list -->

## v1.2.1 (2026-12-11)

### Bug Fixes

- Keep gradients through orthonorm weights when differentiable_ortho=False
  ([`70559fb`](https://github.com/shaham-lab/SpectralNet/commit/70559fb58c8ea895990e8a6e83f77b8383a01099))


## v1.2.0 (2026-12-11)

### Features

- Differentiable QR orthonormalization layer in SpectralNetModel
  ([`ad542ab`](https://github.com/shaham-lab/SpectralNet/commit/ad542ab39aacc764b2f442a15a5a519054f2f356))


## v1.1.0 (2026-04-27)

### Features

- Use canonical QR decomposition in _make_orthonorm_weights
  ([`28a0cc6`](https://github.com/shaham-lab/SpectralNet/commit/28a0cc620251a6b164232810bc8f7fb8d4dddf71))


## v1.0.1 (2026-03-07)

### Bug Fixes

- Add pypi environment to release job for OIDC trusted publishing
  ([`288c464`](https://github.com/shaham-lab/SpectralNet/commit/288c464cb0c7f77f7fcac062ce7bbe87d7701374))


## v1.0.0 (2026-03-07)

### Bug Fixes

- Correct four bugs in core clustering and utility code
  ([`778fb05`](https://github.com/shaham-lab/SpectralNet/commit/778fb05213e4426a54abdb9c71d2abd0cdadcbeb))

### Chores

- Add pixi environment, semantic-release config, and dev extras
  ([`3ace05e`](https://github.com/shaham-lab/SpectralNet/commit/3ace05ed2ef96dda1abd5334c95e80525b88ea4d))

### Continuous Integration

- Add GitHub Actions CI and semantic-release workflows
  ([`c7786fc`](https://github.com/shaham-lab/SpectralNet/commit/c7786fca9a183845d746c6903a4d7e0e80be969e))

### Documentation

- Add pixi development setup instructions to README
  ([`01cde74`](https://github.com/shaham-lab/SpectralNet/commit/01cde74b4aae7abe645e5f378b0935a470745757))

- Update README with Dataset-based large-scale usage pattern
  ([`d2a1e8b`](https://github.com/shaham-lab/SpectralNet/commit/d2a1e8b4cb60152cf834b83c4e13518dfcaa4a87))

### Features

- Dataset-based interface for true out-of-core scalability
  ([`9586b6a`](https://github.com/shaham-lab/SpectralNet/commit/9586b6abb15ad45e58054b0b08edc15235e6d98f))

### Performance Improvements

- Chunked inference in predict/embed and fix get_random_batch
  ([`081ec04`](https://github.com/shaham-lab/SpectralNet/commit/081ec0401a254fa403f84e7888c116938eceb062))

### Refactoring

- Clean up imports, remove dead code, fix docstring
  ([`ebffe72`](https://github.com/shaham-lab/SpectralNet/commit/ebffe722c526a87ace186e1035fad22f44801961))

### Testing

- Add comprehensive test suite (74 tests, 0 warnings)
  ([`e66ed7f`](https://github.com/shaham-lab/SpectralNet/commit/e66ed7fa056d0cc4b1e4da7d75021a7a2b7134c0))


## v0.1.2 (2024-05-24)


## v0.1.1 (2024-02-12)


## v0.1.0 (2023-11-25)


## v0.0.8 (2023-07-11)

- Initial Release
