# Releasing

Versions are published to [npm](https://www.npmjs.com/package/typegpu-stego) by the
`Publish` workflow (`.github/workflows/publish.yml`), when a tag such as `v0.2.0` is
pushed. npm trusts that workflow through OIDC, which npm calls
[trusted publishing](https://docs.npmjs.com/trusted-publishers): no npm token is
stored anywhere, and npm adds a provenance statement that links each version to the
commit and workflow run that built it.

## Each release

1. In a PR, set the new version in `package.json`, and say what changed under a new
   heading in `CHANGELOG.md`. Merge it once CI is green.
2. Tag the merge commit on `master`, and push the tag:

   ```bash
   git tag v0.2.0
   git push origin v0.2.0
   ```

3. The `Publish` workflow runs the checks, checks that the tag matches the version,
   and publishes. If that version is already on npm, it skips publishing rather than
   failing.
4. Write the GitHub release from the tag, with the changelog's notes:
   `gh release create v0.2.0 --notes-file <notes>`.

## Setting up trusted publishing

npm connects a workflow from the package's settings page, so the package has to exist
first. The first version was published by hand:

```bash
npm login
pnpm install
pnpm build
npm publish
```

Then connect the workflow, just before the next release: a new connection expires if
no version is published through it within 2 days.

1. On npmjs.com, open the package's **Settings**, then **Trusted publishing**.
2. Choose **GitHub Actions**, and fill in `hdragos`, `typegpu-stego` and `publish.yml`.
   Allow **npm publish**.
3. Once a version has been published through the workflow, set **Publishing access**
   to **Require two-factor authentication and disallow tokens**.
