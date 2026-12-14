// Helpers puros para varios racimos por imagen (sin dependencias del DOM).
(function () {
  'use strict';

  // img.racimos (array) o, si no existe, el antiguo img.racimo
  function normalize(o) {
    if (o && Array.isArray(o.racimos)) return o.racimos;
    return o && o.racimo ? [o.racimo] : [];
  }

  // Solo polígonos con 3 puntos o más
  function valid(racimos) {
    return (racimos || []).filter(function (r) {
      return r && r.puntos && r.puntos.length >= 3;
    });
  }

  // Ray casting sobre una lista de puntos [[x,y],...]
  function pointInPolygon(x, y, pts) {
    let inside = false;
    for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
      const xi = pts[i][0], yi = pts[i][1], xj = pts[j][0], yj = pts[j][1];
      const intersect = ((yi > y) !== (yj > y)) &&
        (x < (xj - xi) * (y - yi) / (yj - yi) + xi);
      if (intersect) inside = !inside;
    }
    return inside;
  }

  function pointInAny(x, y, racimos) {
    return valid(racimos).some(function (r) { return pointInPolygon(x, y, r.puntos); });
  }

  // Área por fórmula del polígono (shoelace), sumada sobre los válidos
  function totalArea(racimos) {
    return valid(racimos).reduce(function (sum, r) {
      const p = r.puntos;
      let a = 0;
      for (let i = 0, j = p.length - 1; i < p.length; j = i++) {
        a += p[j][0] * p[i][1] - p[i][0] * p[j][1];
      }
      return sum + Math.abs(a) / 2;
    }, 0);
  }

  function bbox(r) {
    const xs = r.puntos.map(function (p) { return p[0]; });
    const ys = r.puntos.map(function (p) { return p[1]; });
    return { x0: Math.min.apply(null, xs), y0: Math.min.apply(null, ys),
             x1: Math.max.apply(null, xs), y1: Math.max.apply(null, ys) };
  }

  const api = { normalize: normalize, valid: valid, pointInAny: pointInAny,
                totalArea: totalArea, bbox: bbox };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else { window.MV = window.MV || {}; window.MV.racimos = api; }
})();
