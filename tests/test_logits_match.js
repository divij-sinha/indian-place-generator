// Verifies js/model.js's logits() matches model_np.py's logits() within
// tolerance (mirrors tests/test_np_matches_torch.py's torch-vs-numpy check).
//
// Run: node tests/test_logits_match.js

const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const { createModel } = require("../js/model.js");

const ROOT = path.join(__dirname, "..");
const ATOL = 1e-4;
const RTOL = 1e-4;

function loadJSON(relPath) {
  return JSON.parse(fs.readFileSync(path.join(ROOT, relPath), "utf8"));
}

function assertClose(actual, expected, label) {
  assert.strictEqual(
    actual.length,
    expected.length,
    `${label}: length mismatch (${actual.length} vs ${expected.length})`
  );
  for (let t = 0; t < expected.length; t++) {
    assert.strictEqual(
      actual[t].length,
      expected[t].length,
      `${label}[${t}]: vocab-dim mismatch`
    );
    for (let v = 0; v < expected[t].length; v++) {
      const a = actual[t][v];
      const e = expected[t][v];
      const tol = ATOL + RTOL * Math.abs(e);
      assert.ok(
        Math.abs(a - e) <= tol,
        `${label}[${t}][${v}]: ${a} vs ${e} (tol ${tol})`
      );
    }
  }
}

function main() {
  const weights = loadJSON("public/weights_flat.json");
  const vocabPayload = loadJSON("public/vocab.json");
  const golden = loadJSON("tests/fixtures/golden_logits.json");

  const model = createModel(
    weights,
    vocabPayload.vocab,
    vocabPayload.rev_vocab
  );

  let count = 0;
  for (const [input, expected] of Object.entries(golden)) {
    const actual = model.logits(input);
    assertClose(actual, expected, `input=${JSON.stringify(input)}`);
    count++;
  }
  console.log(`logits: ${count}/${count} inputs matched within tolerance`);

  // generate(): property checks only (no shared PRNG with Python to compare
  // against exactly). Deterministic fake RNG lets us assert the sampling
  // loop and index bounds are correct without relying on real randomness.
  let callCount = 0;
  const fakeRng = {
    random: () => {
      // Cycle through a few fixed values to exercise different branches
      // without ever landing exactly on a bucket edge.
      const vals = [0.1, 0.5, 0.9, 0.3, 0.7];
      return vals[callCount++ % vals.length];
    },
  };
  const results = model.generate("ka", 5, [9, 27], fakeRng);
  assert.strictEqual(results.length, 5, "generate: should return n results");
  for (const r of results) {
    assert.ok(typeof r.name === "string" && r.name.length > 0, "generate: name should be non-empty string");
    assert.ok(Number.isInteger(r.code), "generate: code should be an integer");
  }
  console.log("generate: property checks passed");

  console.log("ALL TESTS PASSED");
}

main();
