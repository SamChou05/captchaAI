// Tiny perspective rasterizer. Input triangles are in metres, x right, y up, z
// forward.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>
using namespace std;
struct Pt {
  double x, y, z;
};
struct Face {
  Pt v[3];
  double col[3];
};
constexpr int W = 768, H = 432;
constexpr double F = 600.0, NEAR = .1;
vector<Face> mesh;
vector<double> iz(W *H);
vector<int> face(W *H);
struct Camera {
  double x, y, z, yaw, pitch;
};
void triangle(Pt a, Pt b, Pt c, int owner) {
  Pt v[] = {a, b, c};
  for (auto &p : v) {
    p.z = 1. / p.z;
    p.x = W * .5 + F * p.x * p.z;
    p.y = H * .5 - F * p.y * p.z;
  }
  a = v[0];
  b = v[1];
  c = v[2];
  double det = (b.y - c.y) * (a.x - c.x) + (c.x - b.x) * (a.y - c.y);
  if (abs(det) < 1e-10)
    return;
  double u = (b.y - c.y) / det, v0 = (c.x - b.x) / det;
  double w = (c.y - a.y) / det, t = (a.x - c.x) / det;
  int x0 = max(0, (int)floor(min({a.x, b.x, c.x}))),
      x1 = min(W - 1, (int)ceil(max({a.x, b.x, c.x})));
  int y0 = max(0, (int)floor(min({a.y, b.y, c.y}))),
      y1 = min(H - 1, (int)ceil(max({a.y, b.y, c.y})));
  for (int y = y0; y <= y1; ++y) {
    double alpha = u * (x0 + .5 - c.x) + v0 * (y + .5 - c.y);
    double beta = w * (x0 + .5 - c.x) + t * (y + .5 - c.y);
    for (int x = x0; x <= x1; ++x, alpha += u, beta += w) {
      if (alpha < -1e-10 || beta < -1e-10 || alpha + beta > 1.000000001)
        continue;
      double z = c.z + alpha * (a.z - c.z) + beta * (b.z - c.z);
      int k = y * W + x;
      if (z > iz[k] + 1e-10) {
        iz[k] = z;
        face[k] = owner;
      }
    }
  }
}
void paint(Camera cam) {
  fill(iz.begin(), iz.end(), 0);
  fill(face.begin(), face.end(), -1);
  double s = sin(cam.yaw), c = cos(cam.yaw), d = sin(cam.pitch),
         e = cos(cam.pitch);
  for (int i = 0; i < (int)mesh.size(); ++i) {
    Pt pts[3], clip[5];
    for (int j = 0; j < 3; ++j) {
      Pt v = mesh[i].v[j];
      double x = v.x - cam.x, y = v.y - cam.y, z = v.z - cam.z,
             zz = s * x + c * z;
      pts[j] = {c * x - s * z, e * y - d * zz, d * y + e * zz};
    }
    int n = 0;
    for (int j = 0; j < 3; ++j) {
      Pt p = pts[j], q = pts[(j + 1) % 3];
      if (p.z >= NEAR)
        clip[n++] = p;
      if ((p.z >= NEAR) != (q.z >= NEAR)) {
        double h = (NEAR - p.z) / (q.z - p.z);
        clip[n++] = {p.x + h * (q.x - p.x), p.y + h * (q.y - p.y), NEAR};
      }
    }
    for (int j = 1; j + 1 < n; ++j)
      triangle(clip[0], clip[j], clip[j + 1], i);
  }
}

// A static directional shadow map. Coordinates are the light ray's intercept
// on the floor, and each texel stores the highest occluding surface on it.
constexpr int S = 1024;
double shadow[S * S];
double mapx(double x, double y) { return 40 * (x + .52 * y + 12); }
double mapz(double z, double y) { return 40 * (z + .34 * y + 4); }
void lightmap() {
  std::fill(shadow, shadow + S * S, -100.);
  for (const auto &f : mesh) {
    Pt v[3];
    for (int j = 0; j < 3; ++j) {
      const auto p = f.v[j];
      v[j] = {mapx(p.x, p.y), mapz(p.z, p.y), p.y};
    }
    auto a = v[0], b = v[1], c = v[2];
    double det = (b.y - c.y) * (a.x - c.x) + (c.x - b.x) * (a.y - c.y);
    if (abs(det) < 1e-9)
      continue;
    int u0 = max(0, (int)floor(min({a.x, b.x, c.x}))),
        u1 = min(S - 1, (int)ceil(max({a.x, b.x, c.x})));
    int v0 = max(0, (int)floor(min({a.y, b.y, c.y}))),
        v1 = min(S - 1, (int)ceil(max({a.y, b.y, c.y})));
    for (int y = v0; y <= v1; ++y)
      for (int x = u0; x <= u1; ++x) {
        double i =
            ((b.y - c.y) * (x + .5 - c.x) + (c.x - b.x) * (y + .5 - c.y)) / det;
        double j =
            ((c.y - a.y) * (x + .5 - c.x) + (a.x - c.x) * (y + .5 - c.y)) / det;
        if (i < 0 || j < 0 || i + j > 1.)
          continue;
        auto &h = shadow[y * S + x];
        h = max(h, c.z + i * (a.z - c.z) + j * (b.z - c.z));
      }
  }
}
double occlusion(Pt world) {
  double x = mapx(world.x, world.y) - .5, z = mapz(world.z, world.y) - .5;
  if (x < 0 || x >= S - 1 || z < 0 || z >= S - 1)
    return 0.;
  int u = (int)x, v = (int)z;
  auto get = [&](int j) {
    return double(shadow[v * S + u + j] > world.y + .11);
  };
  double dx = x - u, dz = z - v;
  return (1 - dz) * ((1 - dx) * get(0) + dx * get(1)) +
         dz * ((1 - dx) * get(S) + dx * get(S + 1));
}

void output(Camera cam) {
  double s = sin(cam.yaw), co = cos(cam.yaw), d = sin(cam.pitch),
         e = cos(cam.pitch);
  vector<unsigned char> rgb(W * H * 3 / 4);
  for (int y = 0; y < H; y += 2)
    for (int x = 0; x < W; x += 2) {
      double sum[3] = {0, 0, 0};
      for (int j = 0; j < 2; ++j)
        for (int i = 0; i < 2; ++i) {
          int k = (y + j) * W + x + i;
          const double bg[3] = {242, 223, 188};
          const double *col = face[k] < 0 ? bg : mesh[face[k]].col;
          for (int c = 0; c < 3; c++)
            sum[c] += col[c];
        }
      int k = y * W + x;
      double dark = 0;
      if (iz[k] > 0) {
        double z = 1.0 / iz[k], rx = (x + .5 - W * .5) * z / F,
               ry = (H * .5 - y - .5) * z / F;
        double zz = e * z - d * ry;
        dark = occlusion({cam.x + co * rx + s * zz, cam.y + e * ry + d * z,
                          cam.z - s * rx + co * zz});
      }
      for (int c = 0; c < 3; c++)
        sum[c] *= 1. - (.23 - .035 * c) * dark;
      for (int c = 0; c < 3; c++)
        rgb[((y / 2) * (W / 2) + x / 2) * 3 + c] =
            (unsigned char)clamp(round(sum[c] / 4), 0., 255.);
    }
  if (fwrite(rgb.data(), 1, rgb.size(), stdout) != rgb.size())
    exit(3);
}
int main(int argc, char **argv) {
  if (argc != 8)
    return 1;
  ifstream f(argv[1]);
  Face p;
  while (f >> p.v[0].x >> p.v[0].y >> p.v[0].z >> p.v[1].x >> p.v[1].y >>
         p.v[1].z >> p.v[2].x >> p.v[2].y >> p.v[2].z >> p.col[0] >> p.col[1] >>
         p.col[2])
    mesh.push_back(p);
  if (mesh.empty())
    return 2;
  double cy = atof(argv[2]), dx = atof(argv[3]), dz = atof(argv[4]),
         yaw = atof(argv[5]), pitch = atof(argv[6]);
  int frames = atoi(argv[7]);
  if (frames == 0) {
    paint({dx, cy, dz, yaw, pitch});
    fwrite(iz.data(), sizeof(double), iz.size(), stdout);
    return 0;
  }
  lightmap();
  for (int i = 0; i < frames; i++) {
    double h = (double)i / (frames - 1);
    h = h * h * (3. - 2. * h);
    Camera cam{h * dx, cy, h * dz, h * yaw, h * pitch};
    paint(cam);
    output(cam);
  }
}
