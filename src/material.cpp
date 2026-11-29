// Materials: how a surface scatters light (see the Python kernel: pt_bsdf.py). All directions
// point away from the surface point; n is the surface normal on the front side.
#include "pathtracer/pathtracer.hpp"

#include <algorithm>
#include <stdexcept>

namespace pt {

const char* const kKindNames[kKinds] = {"absorber", "diffuse", "mirror",    "glossy",  "glass",
                                        "detector", "metal",   "frosted",   "tabulated", "pattern"};

namespace {

/// Reflectance of a smooth dielectric interface for unpolarised light; eta = index on the
/// arriving side / index beyond. 1 for total reflection.
double fresnel(double cos, double eta) {
  const double sin2 = eta * eta * (1 - cos * cos);
  if (sin2 >= 1) return 1.0;
  const double cos_t = std::sqrt(std::max(0.0, 1 - sin2));
  const double rs = (eta * cos - cos_t) / (eta * cos + cos_t), rp = (cos - eta * cos_t) / (cos + eta * cos_t);
  return 0.5 * (rs * rs + rp * rp);
}

double ggx(double alpha, double cos_h) {
  const double d = cos_h * cos_h * (alpha * alpha - 1) + 1;
  return alpha * alpha / (kPi * d * d);
}

double g1(double alpha, double cos) {
  const double c = std::abs(cos);
  return 2 * c / (c + std::sqrt(alpha * alpha + (1 - alpha * alpha) * c * c));
}

/// A microfacet normal as wo sees them (Heitz 2018); n: the surface normal on the side of wo.
Vec3 visible_normal(double alpha, const Vec3& n, const Vec3& wo, double u1, double u2) {
  Vec3 a, b;
  frame(n, a, b);
  Vec3 v = normalized({alpha * dot(wo, a), alpha * dot(wo, b), dot(wo, n)});
  const double lensq = v.x * v.x + v.y * v.y;
  const Vec3 t1 = lensq > 0 ? Vec3{-v.y, v.x, 0} / std::sqrt(lensq) : Vec3{1, 0, 0};
  const Vec3 t2 = cross(v, t1);
  const double r = std::sqrt(u1), phi = 2 * kPi * u2;
  const double p1 = r * std::cos(phi);
  double p2 = r * std::sin(phi);
  const double s = 0.5 * (1 + v.z);
  p2 = (1 - s) * std::sqrt(std::max(0.0, 1 - p1 * p1)) + s * p2;
  const Vec3 nh = t1 * p1 + t2 * p2 + v * std::sqrt(std::max(0.0, 1 - p1 * p1 - p2 * p2));
  const Vec3 h = normalized({alpha * nh.x, alpha * nh.y, std::max(nh.z, 0.0)});
  return a * h.x + b * h.y + n * h.z;
}

Vec3 cosine(const Vec3& axis, double u1, double u2, double& cos) {
  cos = std::sqrt(1 - u1);
  return around(axis, cos, 2 * kPi * u2);
}

/// Index i with g[i] <= x < g[i + 1], clamped to 0 … size - 2.
int interval(const std::vector<double>& g, double x) {
  const auto it = std::upper_bound(g.begin(), g.end(), x);
  const int i = static_cast<int>(it - g.begin()) - 1;
  return std::clamp(i, 0, static_cast<int>(g.size()) - 2);
}

/// Azimuth of b from the forward side of the plane of incidence of a (0 … pi).
double azimuth(const Vec3& n, const Vec3& a, const Vec3& b, double ca, double cb) {
  const Vec3 at = a - n * ca, bt = b - n * cb;
  const double la = norm(at), lb = norm(bt);
  if (!(la > 1e-12) || !(lb > 1e-12)) return 0.0;
  return std::acos(std::clamp(-dot(at, bt) / (la * lb), -1.0, 1.0));
}

void check_table(const Table& t, const std::string& who) {
  const std::size_t L = t.nm.size(), J = t.theta_in.size();
  if (L == 0 || J == 0 || t.theta_edges.size() < 2 || t.phi_edges.size() < 2)
    throw std::invalid_argument(who + ": a tabulated material needs its table");
  const std::size_t K = t.theta_edges.size() - 1, P = t.phi_edges.size() - 1;
  if (t.reflectance.size() != J * L || t.transmittance.size() != J * L)
    throw std::invalid_argument(who + ": reflectance and transmittance need (J, L) values");
  for (const auto* f : {&t.brdf, &t.btdf})
    if (!f->empty() && f->size() != J * L * K * P)
      throw std::invalid_argument(who + ": brdf and btdf need (J, L, K, P) values");
  bool through = !t.btdf.empty();
  for (double v : t.transmittance) through = through || v > 0;
  if (through && t.index_behind.size() != L)
    throw std::invalid_argument(who + ": transmission needs the index behind");
  for (const auto* g : {&t.nm, &t.theta_in, &t.theta_edges, &t.phi_edges})
    for (std::size_t i = 1; i < g->size(); ++i)
      if (!((*g)[i] > (*g)[i - 1])) throw std::invalid_argument(who + ": the grids of the table must increase");
}

}  // namespace

Materials::Materials(std::vector<Material> rows) : rows_(std::move(rows)) {
  if (rows_.empty()) throw std::invalid_argument("no materials");
  for (std::size_t k = 0; k < rows_.size(); ++k) {
    Material& r = rows_[k];
    const std::string who = "material '" + r.name + "'";
    if (r.name.empty()) throw std::invalid_argument("a material has no name");
    for (std::size_t j = 0; j < k; ++j)
      if (rows_[j].name == r.name) throw std::invalid_argument(who + " is defined twice");
    if (r.kind < 0 || r.kind >= kKinds) throw std::invalid_argument(who + ": unknown kind");
    if (r.kind == kTabulated) check_table(r.table, who);
    const bool glassy = r.kind == kGlass || r.kind == kFrosted;
    if (r.kind != kDiffuse) r.transmittance = 0;
    if (r.reflectance < 0 || r.transmittance < 0 || r.reflectance + r.transmittance > 1 + 1e-12)
      throw std::invalid_argument(who + ": reflectance + transmittance must lie in 0 … 1");
    if ((r.kind == kGlossy || r.kind == kMetal || r.kind == kFrosted) && !(r.roughness > 0 && r.roughness <= 1))
      throw std::invalid_argument(who + ": roughness must lie in 0 … 1 (not 0)");
    if (glassy && r.ior < 1) throw std::invalid_argument(who + ": refractive index below 1");
    if (r.absorption < 0) throw std::invalid_argument(who + ": negative absorption");
    if (!glassy) r.abbe = 0;
    if (r.abbe < 0) throw std::invalid_argument(who + ": negative Abbe number");
    if (r.kind == kAbsorber || r.kind == kDetector) r.spectrum.clear();
    std::sort(r.spectrum.begin(), r.spectrum.end());
    for (const auto& [nm, v] : r.spectrum)
      if (nm <= 0 || v < 0 || (!glassy && v + r.transmittance > 1 + 1e-12))
        throw std::invalid_argument(who + ": its spectrum needs wavelengths above 0 and values " +
                                    (glassy ? "that are not negative" : "in 0 … 1 (with the transmittance)"));
    const double rough = std::max(r.roughness, 1e-3);
    exponent_.push_back(2.0 / (rough * rough) - 2.0);
    alpha_.push_back(std::max(r.roughness * r.roughness, 1e-4));
  }
  tabs_.resize(rows_.size());
  pattern_a_.assign(rows_.size(), -1);
  pattern_b_.assign(rows_.size(), -1);
  for (std::size_t k = 0; k < rows_.size(); ++k) {
    const Material& r = rows_[k];
    if (r.kind != kPattern) continue;
    const std::string who = "material '" + r.name + "'";
    const Pattern& pt = r.pattern;
    if (pt.type < 0 || pt.type > 2) throw std::invalid_argument(who + ": pattern type (checker, stripes or image)");
    if (!(pt.repeat_u > 0 && pt.repeat_v > 0) || pt.duty < 0 || pt.duty > 1)
      throw std::invalid_argument(who + ": repeats above 0, duty in 0 … 1, stripes across u or v");
    if (pt.type == 2) {
      if (pt.width < 1 || pt.height < 1 || pt.image.size() != static_cast<std::size_t>(pt.width) * pt.height)
        throw std::invalid_argument(who + ": the pattern's image needs grey values 0 … 1");
      for (double g : pt.image)
        if (!(g >= 0 && g <= 1)) throw std::invalid_argument(who + ": the pattern's image needs grey values 0 … 1");
    }
    for (int side = 0; side < 2; ++side) {
      const std::string& part = side == 0 ? pt.a : pt.b;
      int found = -1;
      for (std::size_t j = 0; j < rows_.size(); ++j)
        if (rows_[j].name == part) found = static_cast<int>(j);
      if (found < 0) throw std::invalid_argument(who + ": its material '" + part + "' is not defined");
      const int kind = rows_[found].kind;
      if (kind == kGlass || kind == kFrosted || kind == kDetector || kind == kPattern)
        throw std::invalid_argument(who + ": a pattern cannot contain " + kKindNames[kind] + " ('" + part + "')");
      (side == 0 ? pattern_a_ : pattern_b_)[k] = found;
    }
  }
  set_wavelengths({587.56});
}

double Materials::pattern_weight(int m, double u, double v) const {
  const Pattern& pt = rows_[m].pattern;
  u = std::clamp(u, 0.0, 1.0);
  v = std::clamp(v, 0.0, 1.0);
  if (pt.type == 0) {
    const double cu = std::floor(std::min(u * pt.repeat_u, std::ceil(pt.repeat_u) - 1e-9));
    const double cv = std::floor(std::min(v * pt.repeat_v, std::ceil(pt.repeat_v) - 1e-9));
    return std::fmod(cu + cv, 2.0) == 0.0 ? 1.0 : 0.0;
  }
  if (pt.type == 1) {
    const double t = (pt.across_v ? v : u) * pt.repeat_u;
    return t - std::floor(t) < pt.duty ? 1.0 : 0.0;
  }
  const double x = u * (pt.width - 1), y = (1 - v) * (pt.height - 1);
  const int x0 = static_cast<int>(std::floor(x)), y0 = static_cast<int>(std::floor(y));
  const int x1 = std::min(x0 + 1, pt.width - 1), y1 = std::min(y0 + 1, pt.height - 1);
  const double fx = x - x0, fy = y - y0;
  auto at = [&](int yy, int xx) { return pt.image[static_cast<std::size_t>(yy) * pt.width + xx]; };
  return at(y0, x0) * (1 - fx) * (1 - fy) + at(y0, x1) * fx * (1 - fy) + at(y1, x0) * (1 - fx) * fy +
         at(y1, x1) * fx * fy;
}

int Materials::pick(int m, double u, double v, Rng& rng) const {
  if (rows_[m].kind != kPattern) return m;
  return rng.next() < pattern_weight(m, u, v) ? pattern_a_[m] : pattern_b_[m];
}

// ------------------------------------------------------------------------------ tabulated
void Materials::tab_channels(int m, const std::vector<double>& nm) {
  const Table& tb = rows_[m].table;
  Tab& out = tabs_[m];
  const int J = static_cast<int>(tb.theta_in.size()), L = static_cast<int>(tb.nm.size());
  const int K = static_cast<int>(tb.theta_edges.size()) - 1, P = static_cast<int>(tb.phi_edges.size()) - 1;
  const int C = static_cast<int>(nm.size()), KP = K * P;
  out.J = J;
  out.C = C;
  out.K = K;
  out.P = P;
  out.theta_in = tb.theta_in;
  out.theta_edges = tb.theta_edges;
  out.phi_edges = tb.phi_edges;
  out.sin2_edges.resize(K + 1);
  for (int k = 0; k <= K; ++k) out.sin2_edges[k] = std::pow(std::sin(tb.theta_edges[k]), 2);
  out.weights.resize(KP);
  for (int k = 0; k < K; ++k)
    for (int p = 0; p < P; ++p)
      out.weights[k * P + p] =
          (out.sin2_edges[k + 1] - out.sin2_edges[k]) * (tb.phi_edges[p + 1] - tb.phi_edges[p]);
  // linear in the wavelength, constant outside: (index, weight) per channel
  std::vector<int> li(C);
  std::vector<double> lw(C);
  for (int c = 0; c < C; ++c) {
    if (L == 1) {
      li[c] = 0;
      lw[c] = 0;
      continue;
    }
    li[c] = interval(tb.nm, nm[c]);
    lw[c] = std::clamp((nm[c] - tb.nm[li[c]]) / (tb.nm[li[c] + 1] - tb.nm[li[c]]), 0.0, 1.0);
  }
  auto along = [&](const std::vector<double>& a, int j, int c, int inner, int count) {
    const int i0 = li[c], i1 = L == 1 ? 0 : li[c] + 1;
    return a[(j * L + i0) * count + inner] * (1 - lw[c]) + a[(j * L + i1) * count + inner] * lw[c];
  };
  out.r.assign(J * C, 0.0);
  out.t.assign(J * C, 0.0);
  for (int j = 0; j < J; ++j)
    for (int c = 0; c < C; ++c) {
      out.r[j * C + c] = along(tb.reflectance, j, c, 0, 1);
      out.t[j * C + c] = along(tb.transmittance, j, c, 0, 1);
    }
  out.nb.assign(C, 1.0);
  if (!tb.index_behind.empty())
    for (int c = 0; c < C; ++c) {
      const int i0 = li[c], i1 = L == 1 ? 0 : li[c] + 1;
      out.nb[c] = tb.index_behind[i0] * (1 - lw[c]) + tb.index_behind[i1] * lw[c];
    }
  out.diffuse = false;
  for (int lobe = 0; lobe < 2; ++lobe) {
    const std::vector<double>& src = lobe == 0 ? tb.brdf : tb.btdf;
    out.f[lobe].assign(static_cast<std::size_t>(J) * C * KP, 0.0);
    out.s[lobe].assign(J * C, 0.0);
    out.cdf[lobe].assign(static_cast<std::size_t>(J) * C * KP, 0.0);
    for (int j = 0; j < J; ++j)
      for (int c = 0; c < C; ++c) {
        double* f = &out.f[lobe][(static_cast<std::size_t>(j) * C + c) * KP];
        double* cum = &out.cdf[lobe][(static_cast<std::size_t>(j) * C + c) * KP];
        double total = 0;
        for (int b = 0; b < KP; ++b) {
          f[b] = src.empty() ? 0.0 : along(src, j, c, b, KP);
          total += f[b] * out.weights[b];
          cum[b] = total;
        }
        out.s[lobe][j * C + c] = total;
        for (int b = 0; b < KP; ++b) cum[b] = total > 0 ? cum[b] / total : (b + 1.0) / KP;
        if (total > 0) out.diffuse = true;
      }
  }
}

void Materials::tab_row(const Tab& tb, double cos_in, int& j, int& j1, double& w) const {
  const double theta = std::acos(std::clamp(std::abs(cos_in), 0.0, 1.0));
  if (tb.J == 1) {
    j = j1 = 0;
    w = 0;
    return;
  }
  j = interval(tb.theta_in, theta);
  j1 = j + 1;
  w = std::clamp((theta - tb.theta_in[j]) / (tb.theta_in[j1] - tb.theta_in[j]), 0.0, 1.0);
}

int Materials::tab_bin(const Tab& tb, double theta_o, double dphi) const {
  return interval(tb.theta_edges, theta_o) * tb.P + interval(tb.phi_edges, dphi);
}

void Materials::tab_energies(const Tab& tb, double cos_in, int c, double& r, double& t, double& sr,
                             double& st) const {
  int j, j1;
  double w;
  tab_row(tb, cos_in, j, j1, w);
  auto lerp = [&](const std::vector<double>& a) { return a[j * tb.C + c] * (1 - w) + a[j1 * tb.C + c] * w; };
  r = lerp(tb.r);
  t = lerp(tb.t);
  sr = lerp(tb.s[0]);
  st = lerp(tb.s[1]);
}

double Materials::tab_f(const Tab& tb, const Vec3& n, const Vec3& a, const Vec3& b, int c) const {
  const double ca = dot(n, a), cb = dot(n, b);
  const int lobe = ca * cb < 0 ? 1 : 0;
  int j, j1;
  double w;
  tab_row(tb, ca, j, j1, w);
  const int bin = tab_bin(tb, std::acos(std::clamp(std::abs(cb), 0.0, 1.0)), azimuth(n, a, b, ca, cb));
  const std::size_t KP = static_cast<std::size_t>(tb.K) * tb.P;
  const auto& f = tb.f[lobe];
  return f[(static_cast<std::size_t>(j) * tb.C + c) * KP + bin] * (1 - w) +
         f[(static_cast<std::size_t>(j1) * tb.C + c) * KP + bin] * w;
}

double Materials::tab_density(const Tab& tb, const Vec3& n, const Vec3& a, const Vec3& b, int c) const {
  double r, t, sr, st;
  tab_energies(tb, dot(n, a), c, r, t, sr, st);
  const double total = r + t + sr + st;
  return total > 0 ? tab_f(tb, n, a, b, c) * std::abs(dot(n, b)) / total : 0.0;
}

void Materials::set_wavelengths(const std::vector<double>& nm) {
  channels_ = static_cast<int>(nm.size());
  const std::size_t n = rows_.size();
  ior_.assign(n * channels_, 1.0);
  rho_.assign(n * channels_, 0.0);
  absorb_.assign(n * channels_, 0.0);
  const double f = 0.48613, d = 0.58756, c = 0.65627;  // F, d and C line / µm
  for (std::size_t m = 0; m < n; ++m) {
    const Material& r = rows_[m];
    const double b = r.abbe > 0 ? (r.ior - 1) / (r.abbe * (1 / (f * f) - 1 / (c * c))) : 0.0;
    for (int k = 0; k < channels_; ++k) {
      const double lam = nm[k] / 1000.0;
      ior_[m * channels_ + k] = r.ior + b * (1 / (lam * lam) - 1 / (d * d));
      double value = glassy(static_cast<int>(m)) ? r.absorption : r.reflectance;
      if (!r.spectrum.empty()) {  // straight lines between the pairs, the first / last value outside
        const auto& sp = r.spectrum;
        if (nm[k] <= sp.front().first)
          value = sp.front().second;
        else if (nm[k] >= sp.back().first)
          value = sp.back().second;
        else
          for (std::size_t i = 0; i + 1 < sp.size(); ++i)
            if (nm[k] <= sp[i + 1].first) {
              const double w = (nm[k] - sp[i].first) / (sp[i + 1].first - sp[i].first);
              value = sp[i].second + w * (sp[i + 1].second - sp[i].second);
              break;
            }
      }
      (glassy(static_cast<int>(m)) ? absorb_ : rho_)[m * channels_ + k] = value;
      if (glassy(static_cast<int>(m))) rho_[m * channels_ + k] = r.reflectance;
    }
    if (r.kind == kTabulated) tab_channels(static_cast<int>(m), nm);
  }
}

void Materials::eval(int m, const Vec3& n, const Vec3& wo, const Vec3& wi, int channel, bool radiance,
                     double outside, double& f, double& p_fwd, double& p_rev) const {
  f = p_fwd = p_rev = 0;
  const int kind = rows_[m].kind;
  const double co = dot(n, wo), ci = dot(n, wi);
  const bool same = co * ci > 0;
  if (kind == kTabulated) {  // the diffuse part (mirror and refraction are deltas)
    const Tab& tb = tabs_[m];
    f = radiance ? tab_f(tb, n, wi, wo, channel) : tab_f(tb, n, wo, wi, channel);  // the light goes a -> b
    p_fwd = tab_density(tb, n, wo, wi, channel);
    p_rev = tab_density(tb, n, wi, wo, channel);
    return;
  }
  if (kind == kDiffuse) {
    const double rho_ = rho(m, channel), tau = rows_[m].transmittance;
    const double part = same ? rho_ : tau, total = rho_ + tau;
    const double pick = total > 0 ? part / total : 0.0;
    f = part / kPi;
    p_fwd = pick * std::abs(ci) / kPi;
    p_rev = pick * std::abs(co) / kPi;
  } else if (kind == kGlossy) {
    if (!same) return;
    const double e = exponent_[m];
    // cosine between wi and the mirror direction of wo (symmetric in wo and wi)
    const double c = std::clamp(2 * co * ci - dot(wo, wi), 0.0, 1.0);
    const double lobe = std::pow(c, e);
    f = rho(m, channel) * (e + 2) / (2 * kPi) * lobe;
    p_fwd = p_rev = (e + 1) / (2 * kPi) * lobe;
  } else if (kind == kMetal) {
    if (!same) return;
    const double alpha = alpha_[m];
    const Vec3 h = normalized(wo + wi);
    const double dist = ggx(alpha, dot(n, h)), g_o = g1(alpha, co), g_i = g1(alpha, ci);
    const double f0 = rho(m, channel);
    const double fr = f0 + (1 - f0) * std::pow(1 - std::clamp(dot(wo, h), 0.0, 1.0), 5);
    f = fr * dist * g_o * g_i / (4 * std::abs(co * ci));
    p_fwd = g_o * dist / (4 * std::abs(co));
    p_rev = g_i * dist / (4 * std::abs(ci));
  } else if (kind == kFrosted) {
    if (co == 0 || ci == 0) return;
    const double alpha = alpha_[m], index = ior(m, channel);
    const double eta_o = co > 0 ? outside : index, eta_i = ci > 0 ? outside : index;  // on the side of wo, of wi
    const double beyond = co > 0 ? index : outside;                                 // beyond wo's side
    Vec3 h = same ? wo + wi : wo * eta_o + wi * eta_i;
    const double length = norm(h);
    if (!(length > 1e-12)) return;
    h = h / length;
    if (dot(h, n) * co < 0) h = -h;  // onto wo's side
    const double woh = dot(wo, h), wih = dot(wi, h);
    if (!(woh > 0) || !(same ? wih > 0 : wih < 0)) return;
    const double fr = fresnel(std::clamp(woh, 0.0, 1.0), eta_o / beyond);
    const double dist = ggx(alpha, dot(n, h)), g_o = g1(alpha, co), g_i = g1(alpha, ci);
    const double aco = std::abs(co), aci = std::abs(ci);
    if (same) {
      f = fr * dist * g_o * g_i / (4 * aco * aci);
      p_fwd = fr * g_o * dist / (4 * aco);
      p_rev = fr * g_i * dist / (4 * aci);
    } else {
      const double den = eta_o * woh + eta_i * wih;
      const double through = den != 0 ? (1 - fr) * dist * std::abs(woh * wih) / (den * den) : 0.0;
      const double scale = radiance ? eta_o : eta_i;
      f = through * g_o * g_i / (aco * aci) * scale * scale;
      p_fwd = through * g_o * eta_i * eta_i / aco;
      p_rev = through * g_i * eta_o * eta_o / aci;
    }
  }
}

void Materials::sample(int m, const Vec3& n, const Vec3& wo, Rng& rng, bool radiance, int channel, double outside,
                       bool straight, Vec3& wi, double& weight, double& pdf) const {
  const double u1 = rng.next(), u2 = rng.next(), u3 = rng.next();
  wi = {};
  weight = pdf = 0;
  if (straight) {  // a surface between two parts of the same medium
    wi = -wo;
    weight = 1;
    return;
  }
  const int kind = rows_[m].kind;
  const double co = dot(n, wo);
  const double side = co >= 0 ? 1.0 : -1.0;
  if (kind == kTabulated) {  // mirror, refraction, diffuse reflection or transmission, by power
    const Tab& tb = tabs_[m];
    const Vec3 ns = n * side;
    const double aco = std::abs(co);
    double r, t, sr, st;
    tab_energies(tb, co, channel, r, t, sr, st);
    const double total = r + t + sr + st;
    if (!(total > 0)) return;
    const double x = u1 * total;
    if (x < r) {
      wi = ns * (2 * aco) - wo;
      weight = total;
      return;
    }
    if (x < r + t) {  // front side -> into the index behind; back side -> out again
      const double eta = side > 0 ? 1.0 / tb.nb[channel] : tb.nb[channel];
      const double sin2 = eta * eta * (1 - aco * aco);
      if (sin2 >= 1) {
        wi = ns * (2 * aco) - wo;
        weight = total;
      } else {
        wi = wo * (-eta) + ns * (eta * aco - std::sqrt(1 - sin2));
        weight = total * (radiance ? eta * eta : 1.0);
      }
      return;
    }
    const int lobe = x < r + t + sr ? 0 : 1;
    int j, j1;
    double w;
    tab_row(tb, co, j, j1, w);
    const double s0 = tb.s[lobe][j * tb.C + channel] * (1 - w), s1 = tb.s[lobe][j1 * tb.C + channel] * w;
    const int row = u2 * (s0 + s1) < s0 ? j : j1;
    const int KP = tb.K * tb.P;
    const double* cum = &tb.cdf[lobe][(static_cast<std::size_t>(row) * tb.C + channel) * KP];
    const double u4 = rng.next(), u5 = rng.next(), u6 = rng.next();
    const int bin = std::min(static_cast<int>(std::upper_bound(cum, cum + KP, u3) - cum), KP - 1);
    const int k = bin / tb.P, p = bin % tb.P;
    const double sin2_o = tb.sin2_edges[k] + (tb.sin2_edges[k + 1] - tb.sin2_edges[k]) * u4;
    double dphi = tb.phi_edges[p] + (tb.phi_edges[p + 1] - tb.phi_edges[p]) * u5;
    if (u6 >= 0.5) dphi = -dphi;
    const double sin_o = std::sqrt(sin2_o), cos_o = std::sqrt(std::max(0.0, 1 - sin2_o));
    // ex: towards wo in the tangent plane (any tangent at normal incidence), ey = ns x ex
    Vec3 ex = wo - ns * aco;
    const double length = norm(ex);
    if (length > 1e-12) {
      ex = ex / length;
    } else {
      Vec3 b;
      frame(ns, ex, b);
    }
    const Vec3 ey = cross(ns, ex);
    wi = ex * (-sin_o * std::cos(dphi)) + ey * (sin_o * std::sin(dphi)) + ns * (lobe == 1 ? -cos_o : cos_o);
    pdf = tab_density(tb, n, wo, wi, channel);
    const double f = radiance ? tab_f(tb, n, wi, wo, channel) : tab_f(tb, n, wo, wi, channel);
    weight = pdf > 0 ? f * std::abs(dot(n, wi)) / pdf : 0.0;
    return;
  }
  if (kind == kDiffuse) {
    const double rho_ = rho(m, channel), tau = rows_[m].transmittance, total = rho_ + tau;
    const bool reflect = u3 * total < rho_;
    double cos;
    wi = cosine(n * (side * (reflect ? 1.0 : -1.0)), u1, u2, cos);
    weight = total;
    pdf = total > 0 ? (reflect ? rho_ : tau) / total * cos / kPi : 0.0;
  } else if (kind == kMirror) {
    wi = n * (2 * co) - wo;
    weight = rho(m, channel);
  } else if (kind == kGlossy) {
    const double e = exponent_[m];
    const Vec3 mirror = n * (2 * co) - wo;
    const double cos_a = std::pow(u1, 1.0 / (e + 1));
    wi = around(mirror, cos_a, 2 * kPi * u2);
    const double ci = dot(n, wi);
    weight = ci * co > 0 ? rho(m, channel) * (e + 2) / (e + 1) * std::abs(ci) : 0.0;
    pdf = (e + 1) / (2 * kPi) * std::pow(cos_a, e);
  } else if (kind == kMetal || kind == kFrosted) {  // a microfacet seen from wo, then its mirror / lens
    const double alpha = alpha_[m];
    const Vec3 nn = n * side;
    const Vec3 h = visible_normal(alpha, nn, wo, u1, u2);
    const double woh = std::clamp(dot(wo, h), 0.0, 1.0);
    const double aco = std::max(std::abs(co), 1e-300);
    const double dist = ggx(alpha, dot(nn, h)), g_o = g1(alpha, co);
    const bool metal = kind == kMetal;
    const double index = ior(m, channel);
    const double eta = co >= 0 ? outside / index : index / outside;  // n(side of wo) / n(other side)
    const double f0 = rho(m, channel);
    const double fr = metal ? f0 + (1 - f0) * std::pow(1 - woh, 5) : fresnel(woh, eta);
    const bool reflect = metal || u3 < fr;
    const double cos_t = std::sqrt(std::max(0.0, 1 - eta * eta * (1 - woh * woh)));
    wi = reflect ? h * (2 * woh) - wo : wo * (-eta) + h * (eta * woh - cos_t);
    const double ci = dot(nn, wi);
    const bool ok = (reflect ? ci > 0 : ci < 0) && woh > 0;
    weight = ok ? g1(alpha, ci) * (metal ? fr : (reflect || !radiance ? 1.0 : eta * eta)) : 0.0;
    if (reflect) {
      pdf = (metal ? 1.0 : fr) * g_o * dist / (4 * aco);
    } else {
      const double eta_o = co >= 0 ? outside : index, eta_i = co >= 0 ? index : outside;
      const double den = eta_o * woh - eta_i * cos_t;
      pdf = den != 0 ? (1 - fr) * g_o * woh * dist / aco * eta_i * eta_i * cos_t / (den * den) : 0.0;
    }
  } else if (kind == kGlass) {
    const double index = ior(m, channel);
    const double eta = co >= 0 ? outside / index : index / outside;
    const double cos_o = std::abs(co);
    const double cos_t = std::sqrt(std::max(0.0, 1 - eta * eta * (1 - cos_o * cos_o)));
    const bool reflect = u3 < fresnel(cos_o, eta);
    const Vec3 nn = n * side;
    wi = reflect ? nn * (2 * cos_o) - wo : wo * (-eta) + nn * (eta * cos_o - cos_t);
    weight = reflect || !radiance ? 1.0 : eta * eta;
  }
}

}  // namespace pt
