#include "cogitar/math/convex_clip.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace hx::math {
namespace {

using Face = std::vector<Vec3d>;

struct Cut {
    Vec3d normal;
    Vec3d origin_m;
    f64 offset;

    f64 side(Vec3d point_m) const {
        const Vec3d p = (point_m - origin_m) * normal;
        const f64 value = ((p.x + p.y) + p.z) + offset;
        // Bisectors may meet at the same vertex after several rounded cuts.
        const f64 scale = std::abs(p.x) + std::abs(p.y) + std::abs(p.z) + std::abs(offset);
        return std::abs(value) <= 8 * std::numeric_limits<f64>::epsilon() * scale ? 0 : value;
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

void clip_face(const Face& face, const Cut& cut, Face& kept, std::vector<Edge>& rim) {
    kept.clear();
    bool first_on = false;
    bool last_on = false;
    const usize start = rim.size();
    auto append = [&](Vec3d v, bool on) {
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
    if (!has_inside || kept.size() < 3) {
        rim.resize(start);
        kept.clear();
    } else if (first_on && last_on) {
        rim.push_back({kept.front(), kept.back()});
    }
}

void clip(ConvexHulld& hull, const Cut& cut) {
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
    std::vector<Edge> rim;
    for (auto& face : hull.faces) {
        clip_face(face, cut, kept, rim);
        face.swap(kept);
    }
    std::erase_if(hull.faces, [](const Face& face) { return face.empty(); });
    // Reversing each exposed edge gives the cap winding without angle sorting.
    Face cap;
    cap.reserve(rim.size());
    if (!rim.empty()) {
        auto next = rim.front().from;
        while (!rim.empty()) {
            auto edge = std::find_if(rim.begin(), rim.end(), [next](const Edge& e) {
                return e.from == next;
            });
            if (edge == rim.end()) {
                break;
            }
            cap.push_back(next);
            next = edge->to;
            *edge = rim.back();
            rim.pop_back();
        }
        if (rim.empty() && cap.size() >= 3 && next == cap.front()) {
            hull.faces.push_back(std::move(cap));
            return;
        }
    }
    hull.faces.clear();
}

bool contains(const ConvexHulld& bounds, Vec3d site) {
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

f64 radius_squared(const ConvexHulld& hull, Vec3d site) {
    f64 result = 0;
    for (const auto& face : hull.faces) {
        for (auto v : face) {
            result = std::max(result, length_squared(v - site));
        }
    }
    return result;
}

}

ConvexHulld box_hull(Aabbd bounds) {
    const auto [a, g] = bounds;
    if (a.x >= g.x || a.y >= g.y || a.z >= g.z) {
        return {};
    }
    const Vec3d b{g.x, a.y, a.z}, c{g.x, g.y, a.z}, d{a.x, g.y, a.z};
    const Vec3d e{a.x, a.y, g.z}, f{g.x, a.y, g.z}, h{a.x, g.y, g.z};
    return {{{a, d, c, b}, {e, f, g, h}, {a, b, f, e},
             {d, h, g, c}, {a, e, h, d}, {b, c, g, f}}};
}

ConvexHulld clip_convex(ConvexHulld hull, Planed plane) {
    clip(hull, {plane.normal, {}, plane.distance_m});
    return hull;
}

std::vector<ConvexHulld> voronoi_cells(std::span<const Vec3d> points_m,
                                      const ConvexHulld& bounds) {
    std::vector<ConvexHulld> cells(points_m.size());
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

std::vector<ConvexHulld> voronoi_cells(std::span<const Vec3d> points_m, Aabbd bounds) {
    return voronoi_cells(points_m, box_hull(bounds));
}

}
