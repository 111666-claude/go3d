package vec3

import (
	"math"
	"testing"
)

var testTorus = Torus{Center: T{0, 0, 0}, Axis: T{0, 0, 1}, MajorRadius: 2, MinorRadius: 0.5}

func TestTorusRayIntersectionFromOutside(t *testing.T) {
	// Ray from x=4 towards the origin must first hit the tube at x=2.5,
	// i.e. at distance 1.5, with outward normal (1, 0, 0).
	origin := T{4, 0, 0}
	dir := T{-1, 0, 0}
	dist, point, normal, hit := testTorus.RayIntersection(&origin, &dir)
	if !hit {
		t.Fatal("expected hit")
	}
	if math.Abs(float64(dist-1.5)) > 1e-4 {
		t.Errorf("expected distance 1.5, got %v", dist)
	}
	for i, want := range [3]float32{2.5, 0, 0} {
		if math.Abs(float64(point[i]-want)) > 1e-4 {
			t.Errorf("point[%d]: expected %v, got %v", i, want, point[i])
		}
	}
	for i, want := range [3]float32{1, 0, 0} {
		if math.Abs(float64(normal[i]-want)) > 1e-4 {
			t.Errorf("normal[%d]: expected %v, got %v", i, want, normal[i])
		}
	}
	if l := normal.Length(); math.Abs(float64(l-1)) > 1e-4 {
		t.Errorf("normal not unit length: %v", l)
	}
}

func TestTorusRayIntersectionThroughHole(t *testing.T) {
	// Ray through the center hole along the axis must not hit.
	origin := T{0, 0, -4}
	dir := T{0, 0, 1}
	if _, _, _, hit := testTorus.RayIntersection(&origin, &dir); hit {
		t.Error("ray through the center hole reported a hit")
	}
	// Slanted ray through the hole must not hit either.
	origin2 := T{0, 0.5, -4}
	dir2 := T{0, -0.05, 1}
	if _, _, _, hit := testTorus.RayIntersection(&origin2, &dir2); hit {
		t.Error("slanted ray through the center hole reported a hit")
	}
}

func TestTorusRayIntersectionFromInside(t *testing.T) {
	// Origin inside the tube at (2, 0, 0): first exit at x=2.5.
	origin := T{2, 0, 0}
	dir := T{1, 0, 0}
	dist, point, normal, hit := testTorus.RayIntersection(&origin, &dir)
	if !hit {
		t.Fatal("expected hit")
	}
	if math.Abs(float64(dist-0.5)) > 1e-4 {
		t.Errorf("expected distance 0.5, got %v", dist)
	}
	if math.Abs(float64(point[0]-2.5)) > 1e-4 {
		t.Errorf("expected exit point x=2.5, got %v", point[0])
	}
	if normal[0] < 0.999 {
		t.Errorf("expected outward normal (1,0,0), got %v", normal)
	}
}

func TestTorusRayIntersectionInnerWall(t *testing.T) {
	// Ray from the hole center along +x hits the inner wall at x=1.5
	// with the normal pointing back towards the axis.
	origin := T{0, 0, 0}
	dir := T{1, 0, 0}
	dist, _, normal, hit := testTorus.RayIntersection(&origin, &dir)
	if !hit {
		t.Fatal("expected hit")
	}
	if math.Abs(float64(dist-1.5)) > 1e-4 {
		t.Errorf("expected distance 1.5, got %v", dist)
	}
	if normal[0] > -0.999 {
		t.Errorf("expected normal (-1,0,0), got %v", normal)
	}
}

func TestTorusRayIntersectionTangent(t *testing.T) {
	// Ray at z = 0.5 grazes the top of the tube at (2, 0, 0.5).
	origin := T{4, 0, 0.5}
	dir := T{-1, 0, 0}
	dist, point, normal, hit := testTorus.RayIntersection(&origin, &dir)
	if !hit {
		t.Fatal("expected tangential hit")
	}
	if math.Abs(float64(dist-2)) > 1e-3 {
		t.Errorf("expected distance 2, got %v", dist)
	}
	if math.Abs(float64(point[0]-2)) > 1e-3 || math.Abs(float64(point[2]-0.5)) > 1e-3 {
		t.Errorf("expected touch point (2,0,0.5), got %v", point)
	}
	if normal[2] < 0.99 {
		t.Errorf("expected normal (0,0,1), got %v", normal)
	}
}

func TestTorusRayIntersectionMultipleHits(t *testing.T) {
	// Ray along the x-axis through the whole torus intersects the surface
	// four times (t = 1.5, 2.5, 5.5, 6.5); the nearest must be returned.
	origin := T{4, 0, 0}
	dir := T{-1, 0, 0}
	dist, _, _, hit := testTorus.RayIntersection(&origin, &dir)
	if !hit {
		t.Fatal("expected hit")
	}
	if math.Abs(float64(dist-1.5)) > 1e-4 {
		t.Errorf("expected nearest distance 1.5, got %v", dist)
	}
}

func TestTorusRayIntersectionDegenerate(t *testing.T) {
	origin := T{4, 0, 0}
	dir := T{-1, 0, 0}

	degenerate := []Torus{
		{Center: T{0, 0, 0}, Axis: T{0, 0, 0}, MajorRadius: 2, MinorRadius: 0.5},          // zero axis
		{Center: T{0, 0, 0}, Axis: T{0, 0, 1}, MajorRadius: 2, MinorRadius: 0},            // zero minor radius
		{Center: T{0, 0, 0}, Axis: T{0, 0, 1}, MajorRadius: 0, MinorRadius: 0.5},          // zero major radius
		{Center: T{0, 0, 0}, Axis: T{0, 0, 1}, MajorRadius: 2, MinorRadius: -0.5},         // negative minor radius
		{Center: T{0, 0, 0}, Axis: T{0, 0, 1}, MajorRadius: 0.5, MinorRadius: 2},          // minor > major
		{Center: T{0, 0, 0}, Axis: T{0, 0, 1}, MajorRadius: 2, MinorRadius: float32(math.NaN())}, // NaN radius
		{Center: T{0, 0, 0}, Axis: T{0, 0, 1}, MajorRadius: float32(math.Inf(1)), MinorRadius: 0.5}, // Inf radius
		{Center: T{0, 0, 0}, Axis: T{0, 0, float32(math.NaN())}, MajorRadius: 2, MinorRadius: 0.5},  // NaN axis
	}
	for i, torus := range degenerate {
		if _, _, _, hit := torus.RayIntersection(&origin, &dir); hit {
			t.Errorf("case %d: degenerate torus reported a hit", i)
		}
	}

	// Zero and non-finite ray directions must not hit.
	zeroDir := T{0, 0, 0}
	if _, _, _, hit := testTorus.RayIntersection(&origin, &zeroDir); hit {
		t.Error("zero ray direction reported a hit")
	}
	nanOrigin := T{float32(math.NaN()), 0, 0}
	if _, _, _, hit := testTorus.RayIntersection(&nanOrigin, &dir); hit {
		t.Error("NaN ray origin reported a hit")
	}
}

func TestTorusRayIntersectionArbitraryAxis(t *testing.T) {
	// Same torus rotated: axis (1,1,1), ray from far away along -axis
	// through the center must pass through the hole and miss.
	torus := Torus{Center: T{1, 2, 3}, Axis: T{1, 1, 1}, MajorRadius: 2, MinorRadius: 0.5}
	axis := T{1, 1, 1}
	axis.Normalize()
	neg := axis.Scaled(-10)
	origin := Add(&torus.Center, &neg)
	dir := axis
	if _, _, _, hit := torus.RayIntersection(&origin, &dir); hit {
		t.Error("ray through the hole of a rotated torus reported a hit")
	}
	// Ray from the center perpendicular to the axis hits the inner wall
	// at distance R - r = 1.5.
	side := T{1, -1, 0}
	side.Normalize()
	dist, _, _, hit := torus.RayIntersection(&torus.Center, &side)
	if !hit {
		t.Fatal("expected hit")
	}
	if math.Abs(float64(dist-1.5)) > 1e-4 {
		t.Errorf("expected distance 1.5, got %v", dist)
	}
}
