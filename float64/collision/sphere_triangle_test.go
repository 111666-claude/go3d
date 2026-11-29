package collision

import (
	"math"
	"testing"

	collision32 "github.com/ungerik/go3d/collision"
	"github.com/ungerik/go3d/float64/vec3"
	vec32 "github.com/ungerik/go3d/vec3"
)

const testTolerance = 1e-9

// testTriangle is a triangle in the z=0 plane with its centroid at the
// origin and face normal +Z.
var (
	testTriangleA = vec3.T{-1, -1, 0}
	testTriangleB = vec3.T{2, -1, 0}
	testTriangleC = vec3.T{-1, 2, 0}
)

func checkContact(t *testing.T, hit bool, ct float64, point, normal vec3.T,
	wantT float64, wantPoint, wantNormal vec3.T) {
	t.Helper()
	if !hit {
		t.Fatalf("expected hit, got none")
	}
	if math.Abs(ct-wantT) > testTolerance {
		t.Errorf("contact time: got %v, want %v", ct, wantT)
	}
	if !point.PracticallyEquals(&wantPoint, testTolerance) {
		t.Errorf("contact point: got %v, want %v", point, wantPoint)
	}
	if !normal.PracticallyEquals(&wantNormal, testTolerance) {
		t.Errorf("contact normal: got %v, want %v", normal, wantNormal)
	}
}

// TestSweepSphereTriangleThroughCenter is the hand-computed reference scene:
// the sphere moves straight along the face normal through the triangle
// centroid. Contact happens when the center is one radius above the plane:
// 5 - 10*t = 0.5  =>  t = 0.45, contact at the origin with normal +Z.
func TestSweepSphereTriangleThroughCenter(t *testing.T) {
	center := vec3.T{0, 0, 5}
	displacement := vec3.T{0, 0, -10}

	hit, ct, point, normal := SweepSphereTriangle(&center, &displacement, 0.5,
		&testTriangleA, &testTriangleB, &testTriangleC)

	checkContact(t, hit, ct, point, normal,
		0.45, vec3.T{0, 0, 0}, vec3.T{0, 0, 1})
}

// TestSweepSphereTriangleThroughCenterFromBelow is the mirrored reference
// scene approaching against the face normal direction.
func TestSweepSphereTriangleThroughCenterFromBelow(t *testing.T) {
	center := vec3.T{0, 0, -5}
	displacement := vec3.T{0, 0, 10}

	hit, ct, point, normal := SweepSphereTriangle(&center, &displacement, 0.5,
		&testTriangleA, &testTriangleB, &testTriangleC)

	checkContact(t, hit, ct, point, normal,
		0.45, vec3.T{0, 0, 0}, vec3.T{0, 0, -1})
}

// TestSweepSphereTriangleFastTunneling reproduces the motivating case: a
// fast projectile crosses the thin triangle within a single frame. The
// static end positions do not touch the triangle, but the sweep must hit.
func TestSweepSphereTriangleFastTunneling(t *testing.T) {
	center := vec3.T{0.5, 0, 3}
	displacement := vec3.T{0, 0, -30} // ends at z=-27, far behind the wall

	hit, ct, point, normal := SweepSphereTriangle(&center, &displacement, 0.5,
		&testTriangleA, &testTriangleB, &testTriangleC)

	// contact when 3 - 30*t = 0.5 => t = 2.5/30 = 1/12
	checkContact(t, hit, ct, point, normal,
		1.0/12.0, vec3.T{0.5, 0, 0}, vec3.T{0, 0, 1})
}

func TestSweepSphereTriangleInitialOverlap(t *testing.T) {
	center := vec3.T{0, 0, 0.2} // closer than the radius to the face
	displacement := vec3.T{0, 0, -10}

	hit, ct, point, normal := SweepSphereTriangle(&center, &displacement, 0.5,
		&testTriangleA, &testTriangleB, &testTriangleC)

	checkContact(t, hit, ct, point, normal,
		0, vec3.T{0, 0, 0}, vec3.T{0, 0, 1})
}

func TestSweepSphereTriangleBackFacingMotion(t *testing.T) {
	// Above the triangle, moving away from it.
	center := vec3.T{0, 0, 5}
	displacement := vec3.T{0, 0, 10}

	hit, _, _, _ := SweepSphereTriangle(&center, &displacement, 0.5,
		&testTriangleA, &testTriangleB, &testTriangleC)
	if hit {
		t.Error("expected no hit for motion away from the triangle")
	}

	// Below the triangle, moving further away.
	center = vec3.T{0, 0, -5}
	displacement = vec3.T{0, 0, -10}
	hit, _, _, _ = SweepSphereTriangle(&center, &displacement, 0.5,
		&testTriangleA, &testTriangleB, &testTriangleC)
	if hit {
		t.Error("expected no hit for motion away from the triangle")
	}
}

// TestSweepSphereTriangleGrazingEdge sweeps the sphere tangentially along
// the edge AB (the x-axis segment at y=-1, z=0). The path stays at distance
// exactly r from the edge and touches it at t=0.5 in the point (0,-1,0).
func TestSweepSphereTriangleGrazingEdge(t *testing.T) {
	center := vec3.T{0, -3, 0.5}
	displacement := vec3.T{0, 4, 0}

	hit, ct, point, normal := SweepSphereTriangle(&center, &displacement, 0.5,
		&testTriangleA, &testTriangleB, &testTriangleC)

	checkContact(t, hit, ct, point, normal,
		0.5, vec3.T{0, -1, 0}, vec3.T{0, 0, 1})
}

// TestSweepSphereTriangleEdgeHit sweeps the sphere against edge AB from
// outside the triangle. Hand-computed: center(t) = (0, -2+4t, 1-2t), the
// squared distance to the edge line is (4t-1)^2 + (1-2t)^2 = r^2 = 0.25
// which gives t = 0.25 (earliest) with contact point (0,-1,0).
func TestSweepSphereTriangleEdgeHit(t *testing.T) {
	center := vec3.T{0, -2, 1}
	displacement := vec3.T{0, 4, -2}

	hit, ct, point, normal := SweepSphereTriangle(&center, &displacement, 0.5,
		&testTriangleA, &testTriangleB, &testTriangleC)

	checkContact(t, hit, ct, point, normal,
		0.25, vec3.T{0, -1, 0}, vec3.T{0, 0, 1})
}

// TestSweepSphereTriangleVertexHit aims the sphere straight at vertex A.
func TestSweepSphereTriangleVertexHit(t *testing.T) {
	center := vec3.T{-1, -1, 5}
	displacement := vec3.T{0, 0, -10}

	hit, ct, point, normal := SweepSphereTriangle(&center, &displacement, 0.5,
		&testTriangleA, &testTriangleB, &testTriangleC)

	checkContact(t, hit, ct, point, normal,
		0.45, vec3.T{-1, -1, 0}, vec3.T{0, 0, 1})
}

func TestSweepSphereTriangleDegenerate(t *testing.T) {
	// Fully degenerate triangle (a single point at the origin).
	a := vec3.T{0, 0, 0}
	b := vec3.T{0, 0, 0}
	c := vec3.T{0, 0, 0}
	center := vec3.T{0, 0, 5}
	displacement := vec3.T{0, 0, -10}

	hit, ct, point, normal := SweepSphereTriangle(&center, &displacement, 0.5, &a, &b, &c)
	checkContact(t, hit, ct, point, normal,
		0.45, vec3.T{0, 0, 0}, vec3.T{0, 0, 1})

	// Colinear (zero area) triangle on the x-axis segment [0,2].
	a = vec3.T{0, 0, 0}
	b = vec3.T{2, 0, 0}
	c = vec3.T{1, 0, 0}
	center = vec3.T{1, 0, 5}

	hit, ct, point, normal = SweepSphereTriangle(&center, &displacement, 0.5, &a, &b, &c)
	checkContact(t, hit, ct, point, normal,
		0.45, vec3.T{1, 0, 0}, vec3.T{0, 0, 1})
}

func TestSweepSphereTriangleZeroDisplacement(t *testing.T) {
	displacement := vec3.T{0, 0, 0}

	// Not overlapping: no hit.
	center := vec3.T{0, 0, 5}
	hit, _, _, _ := SweepSphereTriangle(&center, &displacement, 0.5,
		&testTriangleA, &testTriangleB, &testTriangleC)
	if hit {
		t.Error("expected no hit for zero displacement without overlap")
	}

	// Overlapping: hit at t=0.
	center = vec3.T{0, 0, 0.3}
	hit, ct, point, normal := SweepSphereTriangle(&center, &displacement, 0.5,
		&testTriangleA, &testTriangleB, &testTriangleC)
	checkContact(t, hit, ct, point, normal,
		0, vec3.T{0, 0, 0}, vec3.T{0, 0, 1})
}

func TestSweepSphereTriangleMiss(t *testing.T) {
	// Passes far beside the triangle.
	center := vec3.T{10, 10, 5}
	displacement := vec3.T{0, 0, -10}

	hit, _, _, _ := SweepSphereTriangle(&center, &displacement, 0.5,
		&testTriangleA, &testTriangleB, &testTriangleC)
	if hit {
		t.Error("expected no hit for a path missing the triangle")
	}

	// Crosses the triangle plane outside the triangle and misses all
	// edges and vertices.
	center = vec3.T{10, 0, 0.4}
	hit, _, _, _ = SweepSphereTriangle(&center, &displacement, 0.5,
		&testTriangleA, &testTriangleB, &testTriangleC)
	if hit {
		t.Error("expected no hit for a path crossing the plane outside the triangle")
	}
}

// TestSweepSphereTriangleFloat32Float64Consistency runs the same scenes
// through the float32 and the float64 implementations and requires the
// results to agree within float32 precision.
func TestSweepSphereTriangleFloat32Float64Consistency(t *testing.T) {
	scenes := []struct {
		center, displacement vec3.T
		radius               float64
		a, b, c              vec3.T
	}{
		{vec3.T{0, 0, 5}, vec3.T{0, 0, -10}, 0.5, testTriangleA, testTriangleB, testTriangleC},
		{vec3.T{0, 0, -5}, vec3.T{0, 0, 10}, 0.5, testTriangleA, testTriangleB, testTriangleC},
		{vec3.T{0.5, 0, 3}, vec3.T{0, 0, -30}, 0.5, testTriangleA, testTriangleB, testTriangleC},
		{vec3.T{0, 0, 0.2}, vec3.T{0, 0, -10}, 0.5, testTriangleA, testTriangleB, testTriangleC},
		{vec3.T{0, -3, 0.5}, vec3.T{0, 4, 0}, 0.5, testTriangleA, testTriangleB, testTriangleC},
		{vec3.T{0, -2, 1}, vec3.T{0, 4, -2}, 0.5, testTriangleA, testTriangleB, testTriangleC},
		{vec3.T{-1, -1, 5}, vec3.T{0, 0, -10}, 0.5, testTriangleA, testTriangleB, testTriangleC},
		{vec3.T{0, 0, 5}, vec3.T{0, 0, -10}, 0.5, vec3.T{0, 0, 0}, vec3.T{0, 0, 0}, vec3.T{0, 0, 0}},
		{vec3.T{1, 0, 5}, vec3.T{0, 0, -10}, 0.5, vec3.T{0, 0, 0}, vec3.T{2, 0, 0}, vec3.T{1, 0, 0}},
		{vec3.T{10, 10, 5}, vec3.T{0, 0, -10}, 0.5, testTriangleA, testTriangleB, testTriangleC},
		{vec3.T{0, 0, 5}, vec3.T{0, 0, 0}, 0.5, testTriangleA, testTriangleB, testTriangleC},
	}

	const tolerance = 1e-4
	for i, s := range scenes {
		hit, ct, point, normal := SweepSphereTriangle(&s.center, &s.displacement, s.radius, &s.a, &s.b, &s.c)

		cen32 := vec32.T{float32(s.center[0]), float32(s.center[1]), float32(s.center[2])}
		d32 := vec32.T{float32(s.displacement[0]), float32(s.displacement[1]), float32(s.displacement[2])}
		a32 := vec32.T{float32(s.a[0]), float32(s.a[1]), float32(s.a[2])}
		b32 := vec32.T{float32(s.b[0]), float32(s.b[1]), float32(s.b[2])}
		c32 := vec32.T{float32(s.c[0]), float32(s.c[1]), float32(s.c[2])}
		hit32, ct32, point32, normal32 := collision32.SweepSphereTriangle(&cen32, &d32, float32(s.radius), &a32, &b32, &c32)

		if hit != hit32 {
			t.Errorf("scene %d: hit mismatch, float64=%v float32=%v", i, hit, hit32)
			continue
		}
		if !hit {
			continue
		}
		if math.Abs(ct-float64(ct32)) > tolerance {
			t.Errorf("scene %d: contact time mismatch, float64=%v float32=%v", i, ct, ct32)
		}
		for j := 0; j < 3; j++ {
			if math.Abs(point[j]-float64(point32[j])) > tolerance {
				t.Errorf("scene %d: contact point mismatch, float64=%v float32=%v", i, point, point32)
				break
			}
			if math.Abs(normal[j]-float64(normal32[j])) > tolerance {
				t.Errorf("scene %d: contact normal mismatch, float64=%v float32=%v", i, normal, normal32)
				break
			}
		}
	}
}
