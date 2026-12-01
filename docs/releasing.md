# Releasing

Versions are released on GitHub by the `Release` workflow (`.github/workflows/release.yml`),
when a tag such as `v0.2.0` is pushed. It builds the package and attaches it to a GitHub
release, so anyone can install it without npm:

```bash
npm install https://github.com/hdragos/typegpu-stego/releases/download/v0.2.0/typegpu-stego-0.2.0.tgz
```

## Each release

1. In a PR, set the new version in `package.json`, and say what changed under a new
   `## 0.2.0` heading in `CHANGELOG.md`. Merge it once CI is green. Update the version in
   the README's install command too.
2. Tag the merge commit on `master`, and push the tag:

   ```bash
   git tag v0.2.0
   git push origin v0.2.0
   ```

3. The `Release` workflow runs the checks, checks that the tag matches the version, and
   packs the package. Then it creates the GitHub release as a draft, with the package and
   the changelog's notes for that version, and publishes it.

Releases are immutable (**Settings** → **General** → **Releases** → **Enable release
immutability**): once published, a release's tag and files can't change, and GitHub adds
an attestation that anyone can check them against. That's why the workflow attaches the
package to a draft before publishing it.

## Publishing to npm later

The package can move to npm at any time, without changes to the library:

1. Create an npm account. npm's two-factor authentication uses passkeys, such as Touch ID
   or one on your phone.
2. Publish the current version by hand: `npm login`, `pnpm install`, `pnpm build`, then
   `npm publish`. npm connects a workflow from the package's settings, so the package has
   to exist first.
3. Add a publish step to the `Release` workflow, with the `id-token: write` permission,
   and connect it under the package's **Settings** → **Trusted publishing** on npmjs.com:
   GitHub Actions, `hdragos`, `typegpu-stego`, `release.yml`, with npm publish allowed.
   Trusted publishing needs npm 11.5.1 or later, which Node 24 brings, and adds
   provenance on its own. A new connection expires if nothing is published through it
   within 2 days.
4. Switch the README's install command to `npm install typegpu-stego`.
