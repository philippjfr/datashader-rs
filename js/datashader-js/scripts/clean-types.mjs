// Removes the declarations that `tsc -p tsconfig.json` writes next to the modules in src/
// (where TypeScript looks for them, since "exports" maps each subpath straight to a .js file).
// They have to go before tsc runs again: it would resolve the imports between the modules to
// the old declarations and then refuse to overwrite its own inputs.
import { readdirSync, rmSync } from 'node:fs';

const src = new URL('../src/', import.meta.url);
for (const f of readdirSync(src)) if (f.endsWith('.d.ts')) rmSync(new URL(f, src));
