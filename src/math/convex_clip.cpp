#include "cogitar/math/convex_clip.hpp"
#include "cogitar/base/assert.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace hx::math {
namespace {

using Face = std::vector<Vec3d>;
constexpr f64 tolerance = 8 * std::numeric_limits<f64>::epsilon();

struct Cut {
    Vec3d normal;
    Vec3d origin_m;
    f64 offset;

    f64 side(Vec3d point_m) const {
        const Vec3d p = (point_m - origin_m) * normal;
        const f64 value = ((p.x + p.y) + p.z) + offset;
        // Bisectors may meet at the same vertex after several rounded cuts.
        const f64 scale = std::abs(p.x) + std::abs(p.y) + std::abs(p.z) + std::abs(offset);
        return std::abs(value) <= tolerance * scale ? 0 : value;
    }
};

struct Edge {
    Vec3d from, to;
};

// Adjacent faces traverse an edge in opposite directions. Always interpolate
// from the retained endpoint so the two copies agree down to the last bit.
Vec3d crossing(Vec3d a, Vec3d b, f64 da, f64 db) {
    if (da > 0) {
        std::swap(a, b);
        std::swap(da, db);
    }
    return a + (b - a) * (da / (da - db));
}

// Keep the same representative on every incident face, not just on the cap.
Vec3d weld(Face& vertices, Vec3d v, Vec3d origin) {
    const f64 scale = std::max({std::abs(v.x), std::abs(v.y), std::abs(v.z),
                                std::abs(origin.x), std::abs(origin.y), std::abs(origin.z)});
    for (auto p : vertices) {
        const auto d = p - v;
        if (std::max({std::abs(d.x), std::abs(d.y), std::abs(d.z)}) <= tolerance * scale) {
            return p;
        }
    }
    vertices.push_back(v);
    return v;
}

void clip_face(const Face& face, const Cut& cut, Face& kept, Face& vertices,
               std::vector<Edge>& rim) {
    kept.clear();
    bool first_on = false;
    bool last_on = false;
    const usize start = rim.size();
    auto append = [&](Vec3d v, bool on) {
        if (on) {
            v = weld(vertices, v, cut.origin_m);
        }
        if (!kept.empty() && kept.back() == v) {
            return;
        }
        if (kept.empty()) {
            first_on = on;
        } else if (last_on && on) {
            rim.push_back({v, kept.back()});
        }
        kept.push_back(v);
        last_on = on;
    };
    Vec3d a = face.back();
    f64 da = cut.side(a);
    bool has_inside = false;
    for (Vec3d b : face) {
        const f64 db = cut.side(b);
        if ((da < 0 && db > 0) || (da > 0 && db < 0)) {
            append(crossing(a, b, da, db), true);
        }
        if (db <= 0) {
            append(b, db == 0);
        }
        has_inside |= db < 0;
        a = b;
        da = db;
    }
    if (kept.size() > 1 && kept.front() == kept.back()) {
        kept.pop_back();
        last_on = false;
    }
    if (!has_inside || kept.size() < 3) {
        rim.resize(start);
        kept.clear();
    } else if (first_on && last_on) {
        rim.push_back({kept.front(), kept.back()});
    }
}

void clip(ConvexPolyhedrond& hull, const Cut& cut) {
    bool inside = false;
    bool outside = false;
    for (const auto& face : hull.faces) {
        for (auto v : face) {
            const auto side = cut.side(v);
            inside |= side < 0;
            outside |= side > 0;
        }
    }
    if (!outside) {
        return;
    }
    if (!inside) {
        hull.faces.clear();
        return;
    }

    Face kept;
    Face vertices;
    std::vector<Edge> rim;
    for (auto& face : hull.faces) {
        clip_face(face, cut, kept, vertices, rim);
        face.swap(kept);
    }
    std::erase_if(hull.faces, [](const Face& face) { return face.empty(); });
    // An edge near a common vertex can lie within the plane tolerance on
    // both surviving faces. Its two opposite copies are internal, not cap edges.
    for (usize i = 0; i < rim.size();) {
        const auto twin = std::find_if(rim.begin() + i + 1, rim.end(), [&](Edge e) {
            return e.from == rim[i].to && e.to == rim[i].from;
        });
        if (twin == rim.end()) {
            ++i;
        } else {
            rim.erase(twin);
            rim.erase(rim.begin() + i);
        }
    }
    // A rounded common vertex can expose another tiny loop touching the main
    // one. Close each cycle separately rather than joining them with a spike.
    // If welding collapsed the whole cut, all edges already have twins.
    Face path;
    while (!rim.empty()) {
        const auto next = path.empty() ? rim.front().from : path.back();
        auto edge = std::find_if(rim.begin(), rim.end(), [next](const Edge& e) {
            return e.from == next;
        });
        HX_CHECK(edge != rim.end());
        if (path.empty()) {
            path.push_back(next);
        }
        const auto end = edge->to;
        *edge = rim.back();
        rim.pop_back();
        const auto cycle = std::find(path.begin(), path.end(), end);
        if (cycle == path.end()) {
            path.push_back(end);
        } else {
            HX_CHECK(path.end() - cycle >= 3);
            hull.faces.emplace_back(cycle, path.end());
            if (cycle == path.begin()) {
                path.clear();
            } else {
                path.erase(cycle + 1, path.end());
            }
        }
    }
    HX_CHECK(path.empty());
}

bool contains(const ConvexPolyhedrond& bounds, Vec3d site) {
    for (const auto& face : bounds.faces) {
        Vec3d normal{};
        for (usize i = 2; i < face.size(); ++i) {
            normal = normal + cross(face[i - 1] - face[0], face[i] - face[0]);
        }
        if (Cut{normal, face[0], 0}.side(site) > 0) {
            return false;
        }
    }
    return !bounds.faces.empty();
}

f64 radius_squared(const ConvexPolyhedrond& hull, Vec3d site) {
    f64 result = 0;
    for (const auto& face : hull.faces) {
        for (auto v : face) {
            result = std::max(result, length_squared(v - site));
        }
    }
    return result;
}

}

ConvexPolyhedrond box_hull(const Aabbd& bounds) {
    const auto [a, g] = bounds;
    if (a.x >= g.x || a.y >= g.y || a.z >= g.z) {
        return {};
    }
    const Vec3d b{g.x, a.y, a.z}, c{g.x, g.y, a.z}, d{a.x, g.y, a.z};
    const Vec3d e{a.x, a.y, g.z}, f{g.x, a.y, g.z}, h{a.x, g.y, g.z};
    return {{{a, d, c, b}, {e, f, g, h}, {a, b, f, e},
             {d, h, g, c}, {a, e, h, d}, {b, c, g, f}}};
}

ConvexPolyhedrond clip_convex(ConvexPolyhedrond hull, const Planed& plane) {
    clip(hull, {plane.normal, {}, plane.distance_m});
    return hull;
}

std::vector<ConvexPolyhedrond> voronoi_cells(std::span<const Vec3d> points_m,
                                            const ConvexPolyhedrond& bounds) {
    std::vector<ConvexPolyhedrond> cells(points_m.size());
    std::vector<usize> sites;
    for (usize i = 0; i < points_m.size(); ++i) {
        if (contains(bounds, points_m[i]) &&
            std::none_of(sites.begin(), sites.end(), [&](usize j) {
                return points_m[i] == points_m[j];
            })) {
            sites.push_back(i);
        }
    }

    std::vector<std::pair<f64, usize>> neighbours;
    for (usize i : sites) {
        const Vec3d site = points_m[i];
        neighbours.clear();
        for (usize j : sites) {
            if (j != i) {
                neighbours.emplace_back(length_squared(points_m[j] - site), j);
            }
        }
        // Index breaks all distance ties, including regular grids.
        std::sort(neighbours.begin(), neighbours.end());
        auto& cell = cells[i];
        cell = bounds;
        for (const auto& [distance2, j] : neighbours) {
            // Beyond twice the radius even the closest bisector misses the cell.
            if (distance2 > 4 * radius_squared(cell, site)) {
                break;
            }
            const auto delta = points_m[j] - site;
            clip(cell, {delta, site, -0.5 * distance2});
        }
    }
    return cells;
}

std::vector<ConvexPolyhedrond> voronoi_cells(std::span<const Vec3d> points_m, const Aabbd& bounds) {
    return voronoi_cells(points_m, box_hull(bounds));
}

}
