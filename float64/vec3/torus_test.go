package vec3

import (
	"math"
	"testing"

	vec3f "github.com/ungerik/go3d/vec3"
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
	if math.Abs(dist-1.5) > 1e-9 {
		t.Errorf("expected distance 1.5, got %v", dist)
	}
	for i, want := range [3]float64{2.5, 0, 0} {
		if math.Abs(point[i]-want) > 1e-9 {
			t.Errorf("point[%d]: expected %v, got %v", i, want, point[i])
		}
	}
	for i, want := range [3]float64{1, 0, 0} {
		if math.Abs(normal[i]-want) > 1e-9 {
			t.Errorf("normal[%d]: expected %v, got %v", i, want, normal[i])
		}
	}
	if l := normal.Length(); math.Abs(l-1) > 1e-9 {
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
	if math.Abs(dist-0.5) > 1e-9 {
		t.Errorf("expected distance 0.5, got %v", dist)
	}
	if math.Abs(point[0]-2.5) > 1e-9 {
		t.Errorf("expected exit point x=2.5, got %v", point[0])
	}
	if normal[0] < 0.999999999 {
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
	if math.Abs(dist-1.5) > 1e-9 {
		t.Errorf("expected distance 1.5, got %v", dist)
	}
	if normal[0] > -0.999999999 {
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
	if math.Abs(dist-2) > 1e-6 {
		t.Errorf("expected distance 2, got %v", dist)
	}
	if math.Abs(point[0]-2) > 1e-6 || math.Abs(point[2]-0.5) > 1e-6 {
		t.Errorf("expected touch point (2,0,0.5), got %v", point)
	}
	if normal[2] < 0.999999 {
		t.Errorf("expected normal (0,0,1), got %v", normal)
	}
}

func TestTorusRayIntersectionDegenerate(t *testing.T) {
	origin := T{4, 0, 0}
	dir := T{-1, 0, 0}

	degenerate := []Torus{
		{Center: T{0, 0, 0}, Axis: T{0, 0, 0}, MajorRadius: 2, MinorRadius: 0.5},   // zero axis
		{Center: T{0, 0, 0}, Axis: T{0, 0, 1}, MajorRadius: 2, MinorRadius: 0},     // zero minor radius
		{Center: T{0, 0, 0}, Axis: T{0, 0, 1}, MajorRadius: 0, MinorRadius: 0.5},   // zero major radius
		{Center: T{0, 0, 0}, Axis: T{0, 0, 1}, MajorRadius: 2, MinorRadius: -0.5},  // negative minor radius
		{Center: T{0, 0, 0}, Axis: T{0, 0, 1}, MajorRadius: 0.5, MinorRadius: 2},   // minor > major
		{Center: T{0, 0, 0}, Axis: T{0, 0, 1}, MajorRadius: 2, MinorRadius: math.NaN()},   // NaN radius
		{Center: T{0, 0, 0}, Axis: T{0, 0, 1}, MajorRadius: math.Inf(1), MinorRadius: 0.5}, // Inf radius
		{Center: T{0, 0, 0}, Axis: T{0, 0, math.NaN()}, MajorRadius: 2, MinorRadius: 0.5},  // NaN axis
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
	nanOrigin := T{math.NaN(), 0, 0}
	if _, _, _, hit := testTorus.RayIntersection(&nanOrigin, &dir); hit {
		t.Error("NaN ray origin reported a hit")
	}
}

func TestTorusRayIntersectionArbitraryAxis(t *testing.T) {
	// Same torus rotated: axis (1,1,1), ray from far away along the axis
	// through the center must pass through the hole and miss.
	torus := Torus{Center: T{1, 2, 3}, Axis: T{1, 1, 1}, MajorRadius: 2, MinorRadius: 0.5}
	axis := T{1, 1, 1}
	axis.Normalize()
	neg := axis.Scaled(-10)
	origin := Add(&torus.Center, &neg)
	if _, _, _, hit := torus.RayIntersection(&origin, &axis); hit {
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
	if math.Abs(dist-1.5) > 1e-9 {
		t.Errorf("expected distance 1.5, got %v", dist)
	}
}

func TestTorusRayIntersectionFloat32Consistency(t *testing.T) {
	// The float32 and float64 implementations must agree within float32
	// rounding tolerance.
	torus32 := vec3f.Torus{Center: vec3f.T{0, 0, 0}, Axis: vec3f.T{0, 0, 1}, MajorRadius: 2, MinorRadius: 0.5}
	origin32 := vec3f.T{4, 0, 0}
	dir32 := vec3f.T{-1, 0, 0}
	dist32, point32, normal32, hit32 := torus32.RayIntersection(&origin32, &dir32)

	origin := T{4, 0, 0}
	dir := T{-1, 0, 0}
	dist, point, normal, hit := testTorus.RayIntersection(&origin, &dir)

	if hit32 != hit {
		t.Fatalf("hit mismatch: float32=%v float64=%v", hit32, hit)
	}
	if !hit {
		return
	}
	const tol = 1e-4
	if math.Abs(float64(dist32)-dist) > tol {
		t.Errorf("distance mismatch: float32=%v float64=%v", dist32, dist)
	}
	for i := 0; i < 3; i++ {
		if math.Abs(float64(point32[i])-point[i]) > tol {
			t.Errorf("point[%d] mismatch: float32=%v float64=%v", i, point32[i], point[i])
		}
		if math.Abs(float64(normal32[i])-normal[i]) > tol {
			t.Errorf("normal[%d] mismatch: float32=%v float64=%v", i, normal32[i], normal[i])
		}
	}
}
