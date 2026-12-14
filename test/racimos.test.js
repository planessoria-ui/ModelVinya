'use strict';
const test = require('node:test');
const assert = require('node:assert');
const R = require('../js/racimos.js');

const sq = function (s) { return { puntos: [[0, 0], [s, 0], [s, s], [0, s]], closed: true }; };

test('normalize: racimo antiguo -> array', function () {
  const r = sq(10);
  assert.deepStrictEqual(R.normalize({ racimo: r }), [r]);
});
test('normalize: racimo null -> []', function () {
  assert.deepStrictEqual(R.normalize({ racimo: null }), []);
  assert.deepStrictEqual(R.normalize({}), []);
});
test('normalize: racimos tiene prioridad', function () {
  const a = sq(10), b = sq(20);
  assert.deepStrictEqual(R.normalize({ racimos: [a, b], racimo: sq(5) }), [a, b]);
});
test('valid: descarta <3 puntos', function () {
  const a = sq(10), c = { puntos: [[0, 0], [1, 1]], closed: false };
  assert.deepStrictEqual(R.valid([a, c]), [a]);
});
test('pointInAny', function () {
  assert.strictEqual(R.pointInAny(5, 5, [sq(10)]), true);
  assert.strictEqual(R.pointInAny(15, 5, [sq(10)]), false);
  assert.strictEqual(R.pointInAny(1, 1, [{ puntos: [[0, 0], [10, 10]], closed: false }]), false);
  assert.strictEqual(R.pointInAny(15, 5, [sq(10), sq(20)]), true);
});
test('totalArea', function () {
  assert.strictEqual(R.totalArea([sq(10), sq(20)]), 500);
  assert.strictEqual(R.totalArea([sq(10), { puntos: [[0, 0], [5, 5]] }]), 100);
});
test('bbox triangulo', function () {
  assert.deepStrictEqual(
    R.bbox({ puntos: [[2, 3], [10, 4], [6, 9]], closed: true }),
    { x0: 2, y0: 3, x1: 10, y1: 9 });
});
