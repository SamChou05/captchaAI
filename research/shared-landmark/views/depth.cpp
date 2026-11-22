#include <algorithm>
#include <cmath>

// Each input vertex contains projected x,y,depth and brightness. The closest
// intersection has the largest depth. q=null means regular integer-pixel grid.
extern "C" void intersect(int ntri, const int *tri, const double *vertices,
                          int size, int n, const double *q, double *out) {
  const double tol = 1e-8;
  for (int t = 0; t < ntri; t++) {
    const double *a = vertices + 4 * tri[3 * t],
                 *b = vertices + 4 * tri[3 * t + 1],
                 *c = vertices + 4 * tri[3 * t + 2];
    double bx = b[0] - a[0], by = b[1] - a[1], cx = c[0] - a[0],
           cy = c[1] - a[1];
    double det = bx * cy - by * cx;
    if (std::abs(det) < 1e-12)
      continue;
    double l = std::min({a[0], b[0], c[0]}) - tol,
           r = std::max({a[0], b[0], c[0]}) + tol;
    double u = std::min({a[1], b[1], c[1]}) - tol,
           d = std::max({a[1], b[1], c[1]}) + tol;
    auto sample = [&](int j, double x, double y) {
      double s = ((x - a[0]) * cy - (y - a[1]) * cx) / det;
      double h = (bx * (y - a[1]) - by * (x - a[0])) / det;
      if (s < -tol || h < -tol || s + h > 1 + tol)
        return;
      double z = a[2] + s * (b[2] - a[2]) + h * (c[2] - a[2]);
      if (z > out[2 * j]) {
        out[2 * j] = z;
        out[2 * j + 1] = a[3] + s * (b[3] - a[3]) + h * (c[3] - a[3]);
      }
    };
    if (q) {
      for (int j = 0; j < n; j++) {
        double x = q[2 * j], y = q[2 * j + 1];
        if (x >= l && x <= r && y >= u && y <= d)
          sample(j, x, y);
      }
    } else {
      int maxx = std::min(size - 1, int(std::floor(r))),
          maxy = std::min(size - 1, int(std::floor(d)));
      for (int y = std::max(0, int(std::ceil(u))); y <= maxy; y++)
        for (int x = std::max(0, int(std::ceil(l))); x <= maxx; x++)
          sample(y * size + x, x, y);
    }
  }
}
