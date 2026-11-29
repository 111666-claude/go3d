package vec3

import (
	"math"
	"testing"
)

type capsuleTest struct {
	name    string
	a, b    T
	radius  float64
	origin  T
	dir     T
	wantHit bool
	wantT   float64
	wantP   T
	wantN   T
	wantReg HitRegion
	eps     float64
}

func capsuleZ(radius float64) Capsule {
	return Capsule{A: T{0, 0, -1}, B: T{0, 0, 1}, Radius: radius}
}

func TestCapsuleIntersectZAxisOrthogonal(t *testing.T) {
	capsule := capsuleZ(1)

	tests := []capsuleTest{
		{
			name: "shaft orthogonal from +X",
			a:    capsule.A, b: capsule.B, radius: 1,
			origin: T{3, 0, 0}, dir: T{-1, 0, 0},
			wantHit: true, wantT: 2, wantP: T{1, 0, 0}, wantN: T{1, 0, 0}, wantReg: HitRegionShaft,
		},
		{
			name: "shaft orthogonal from -Y at offset Z",
			a:    capsule.A, b: capsule.B, radius: 1,
			origin: T{0, -2, 0.5}, dir: T{0, 1, 0},
			wantHit: true, wantT: 1, wantP: T{0, -1, 0.5}, wantN: T{0, -1, 0}, wantReg: HitRegionShaft,
		},
		{
			name: "cap A straight on the axis",
			a:    capsule.A, b: capsule.B, radius: 1,
			origin: T{0, 0, -3}, dir: T{0, 0, 1},
			wantHit: true, wantT: 1, wantP: T{0, 0, -2}, wantN: T{0, 0, -1}, wantReg: HitRegionCapA,
		},
		{
			name: "cap B straight on the axis",
			a:    capsule.A, b: capsule.B, radius: 1,
			origin: T{0, 0, 3}, dir: T{0, 0, -1},
			wantHit: true, wantT: 1, wantP: T{0, 0, 2}, wantN: T{0, 0, 1}, wantReg: HitRegionCapB,
		},
		{
			name: "cap diagonal hits hemisphere, not shaft",
			a:    capsule.A, b: capsule.B, radius: 1,
			origin: T{0, 3, -3}, dir: T{0, -1, 1},
			wantHit: true, wantT: 2, wantP: T{0, 1, -1}, wantN: T{0, 1, 0}, wantReg: HitRegionCapA,
		},
		{
			name: "corner outside the capsule that a bounding box would catch",
			a:    capsule.A, b: capsule.B, radius: 1,
			origin: T{3, 0, 3}, dir: T{-1, 0, 0},
			wantHit: false,
		},
		{
			name: "ray pointing away misses",
			a:    capsule.A, b: capsule.B, radius: 1,
			origin: T{3, 0, 0}, dir: T{1, 0, 0},
			wantHit: false,
		},
		{
			name: "non unit direction returns parameter not distance",
			a:    capsule.A, b: capsule.B, radius: 1,
			origin: T{6, 0, 0}, dir: T{-2, 0, 0},
			wantHit: true, wantT: 2.5, wantP: T{1, 0, 0}, wantN: T{1, 0, 0}, wantReg: HitRegionShaft,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assertCapsuleHit(t, tt)
		})
	}
}

func TestCapsuleIntersectInsideAndTangent(t *testing.T) {
	capsule := capsuleZ(1)

	tests := []capsuleTest{
		{
			name: "origin inside shaft exits through the shaft",
			a:    capsule.A, b: capsule.B, radius: 1,
			origin: T{0, 0, 0}, dir: T{1, 0, 0},
			wantHit: true, wantT: 1, wantP: T{1, 0, 0}, wantN: T{1, 0, 0}, wantReg: HitRegionShaft,
		},
		{
			name: "origin at cap B center exits the cap pole",
			a:    capsule.A, b: capsule.B, radius: 1,
			origin: T{0, 0, 1}, dir: T{0, 0, 1},
			wantHit: true, wantT: 1, wantP: T{0, 0, 2}, wantN: T{0, 0, 1}, wantReg: HitRegionCapB,
		},
		{
			name: "origin at cap A center exits backwards",
			a:    capsule.A, b: capsule.B, radius: 1,
			origin: T{0, 0, -1}, dir: T{0, 0, -1},
			wantHit: true, wantT: 1, wantP: T{0, 0, -2}, wantN: T{0, 0, -1}, wantReg: HitRegionCapA,
		},
		{
			name: "interior ray parallel to axis exits through cap",
			a:    capsule.A, b: capsule.B, radius: 1,
			origin: T{0.5, 0, 0}, dir: T{0, 0, 1},
			wantHit: true, wantT: 1 + math.Sqrt(0.75),
			wantP: T{0.5, 0, 1 + math.Sqrt(0.75)},
			wantN: T{0.5, 0, math.Sqrt(0.75)}, wantReg: HitRegionCapB,
		},
		{
			name: "tangent ray on the shaft meets the cap seam",
			a:    capsule.A, b: capsule.B, radius: 1,
			origin: T{1, 0, -3}, dir: T{0, 0, 1},
			wantHit: true, wantT: 2, wantP: T{1, 0, -1}, wantN: T{1, 0, 0}, wantReg: HitRegionCapA,
		},
		{
			name: "tangent ray along the shaft",
			a:    capsule.A, b: capsule.B, radius: 1,
			origin: T{1, 0, 0}, dir: T{0, 0, 1},
			wantHit: true, wantT: 0, wantP: T{1, 0, 0}, wantN: T{1, 0, 0}, wantReg: HitRegionShaft,
		},
		{
			name: "origin on the surface pointing outward",
			a:    capsule.A, b: capsule.B, radius: 1,
			origin: T{1, 0, 0}, dir: T{1, 0, 0},
			wantHit: true, wantT: 0, wantP: T{1, 0, 0}, wantN: T{1, 0, 0}, wantReg: HitRegionShaft,
		},
		{
			name: "parallel ray outside the radius misses",
			a:    capsule.A, b: capsule.B, radius: 1,
			origin: T{3, 0, -3}, dir: T{0, 0, 1},
			wantHit: false,
		},
		{
			// Origin inside the cap B hemisphere, ray pointing through the
			// whole body: intermediate sphere roots are not capsule surface,
			// so the nearest hit is the far cap A pole at t == 3.5.
			name: "origin inside cap pointing inward traverses to the far cap",
			a:    capsule.A, b: capsule.B, radius: 1,
			origin: T{0, 0, 1.5}, dir: T{0, 0, -1},
			wantHit: true, wantT: 3.5, wantP: T{0, 0, -2},
			wantN: T{0, 0, -1}, wantReg: HitRegionCapA,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assertCapsuleHit(t, tt)
		})
	}
}

func TestCapsuleIntersectDegenerate(t *testing.T) {
	capsule := capsuleZ(1)
	nan := math.NaN()
	inf := math.Inf(1)

	tests := []struct {
		name    string
		capsule Capsule
		origin  T
		dir     T
	}{
		{"zero length axis is a sphere", Capsule{A: capsule.A, B: capsule.A, Radius: 1}, T{3, 0, -1}, T{-1, 0, 0}},
		{"zero direction", capsule, T{3, 0, 0}, T{0, 0, 0}},
		{"zero radius", Capsule{A: capsule.A, B: capsule.B, Radius: 0}, T{3, 0, 0}, T{-1, 0, 0}},
		{"negative radius", Capsule{A: capsule.A, B: capsule.B, Radius: -1}, T{3, 0, 0}, T{-1, 0, 0}},
		{"NaN origin", capsule, T{3, nan, 0}, T{-1, 0, 0}},
		{"infinite direction", capsule, T{3, 0, 0}, T{inf, 0, 0}},
		{"NaN direction component", capsule, T{3, 0, 0}, T{-1, nan, 0}},
		{"NaN axis endpoint", Capsule{A: T{nan, 0, -1}, B: capsule.B, Radius: 1}, T{3, 0, 0}, T{-1, 0, 0}},
		{"infinite radius", Capsule{A: capsule.A, B: capsule.B, Radius: inf}, T{3, 0, 0}, T{-1, 0, 0}},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if tt.name == "zero length axis is a sphere" {
				hit, ok := tt.capsule.IntersectRay(&tt.origin, &tt.dir)
				if !ok {
					t.Fatal("expected sphere hit for zero-length axis")
				}
				if hit.Region != HitRegionCapA {
					t.Errorf("expected HitRegionCapA for degenerate sphere, got %d", hit.Region)
				}
				if !approx64(hit.T, 2, 1e-12) {
					t.Errorf("expected t=2, got %v", hit.T)
				}
				if !vecApprox64(hit.Point, T{1, 0, -1}, 1e-12) {
					t.Errorf("unexpected hit point %v", hit.Point)
				}
				if !vecApprox64(hit.Normal, T{1, 0, 0}, 1e-12) {
					t.Errorf("unexpected normal %v", hit.Normal)
				}
				return
			}
			if hit, ok := tt.capsule.IntersectRay(&tt.origin, &tt.dir); ok {
				t.Errorf("expected no hit, got %+v", hit)
			}
		})
	}
}

func assertCapsuleHit(t *testing.T, tt capsuleTest) {
	t.Helper()
	capsule := Capsule{A: tt.a, B: tt.b, Radius: tt.radius}
	hit, ok := capsule.IntersectRay(&tt.origin, &tt.dir)
	if !tt.wantHit {
		if ok {
			t.Fatalf("expected miss, got hit %+v", hit)
		}
		return
	}
	if !ok {
		t.Fatalf("expected hit, got miss")
	}
	eps := tt.eps
	if eps == 0 {
		eps = 1e-12
	}
	if !approx64(hit.T, tt.wantT, eps) {
		t.Errorf("t: got %v want %v", hit.T, tt.wantT)
	}
	if !vecApprox64(hit.Point, tt.wantP, eps) {
		t.Errorf("point: got %v want %v", hit.Point, tt.wantP)
	}
	if !vecApprox64(hit.Normal, tt.wantN, eps) {
		t.Errorf("normal: got %v want %v", hit.Normal, tt.wantN)
	}
	if nLen := hit.Normal.Length(); !approx64(nLen, 1, eps) {
		t.Errorf("normal not unit length: %v (len %v)", hit.Normal, nLen)
	}
	if hit.Region != tt.wantReg {
		t.Errorf("region: got %d want %d", hit.Region, tt.wantReg)
	}
	rayPoint := T{
		tt.origin[0] + hit.T*tt.dir[0],
		tt.origin[1] + hit.T*tt.dir[1],
		tt.origin[2] + hit.T*tt.dir[2],
	}
	if !vecApprox64(hit.Point, rayPoint, eps) {
		t.Errorf("point %v is not on the ray %v", hit.Point, rayPoint)
	}
	if hit.T < 0 {
		t.Errorf("t must be non-negative, got %v", hit.T)
	}
}

func approx64(a, b, eps float64) bool {
	return math.Abs(a-b) <= eps
}

func vecApprox64(a, b T, eps float64) bool {
	return approx64(a[0], b[0], eps) && approx64(a[1], b[1], eps) && approx64(a[2], b[2], eps)
}
