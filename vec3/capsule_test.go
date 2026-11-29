package vec3

import (
	stdmath "math"
	"testing"

	f64 "github.com/ungerik/go3d/float64/vec3"
	math "github.com/ungerik/go3d/fmath"
)

// capsuleTest is a ray/capsule intersection scenario expressed with plain
// float values so the same table drives the float32 and float64 packages.
type capsuleTest struct {
	name    string
	a, b    T
	radius  float32
	origin  T
	dir     T
	wantHit bool
	wantT   float32
	wantP   T
	wantN   T
	wantReg HitRegion
	eps     float32
}

func capsuleZ(radius float32) Capsule {
	return Capsule{A: T{0, 0, -1}, B: T{0, 0, 1}, Radius: radius}
}

func TestCapsuleIntersectZAxisOrthogonal(t *testing.T) {
	// Capsule along the Z axis: A=(0,0,-1), B=(0,0,1), radius 1.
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
			// Origin on the axis: the ray leaves through the shaft wall.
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
			// Origin (0.5,0,0) strictly inside, ray parallel to the axis:
			// it exits the cap B hemisphere at z = 1 + sqrt(1-0.25).
			name: "interior ray parallel to axis exits through cap",
			a:    capsule.A, b: capsule.B, radius: 1,
			origin: T{0.5, 0, 0}, dir: T{0, 0, 1},
			wantHit: true, wantT: 1 + float32(math.Sqrt(0.75)),
			wantP: T{0.5, 0, 1 + float32(math.Sqrt(0.75))},
			wantN: T{0.5, 0, float32(math.Sqrt(0.75))}, wantReg: HitRegionCapB,
			eps: 1e-6,
		},
		{
			// Ray grazing the shaft perpendicular: touches at one point.
			name: "tangent ray on the shaft",
			a:    capsule.A, b: capsule.B, radius: 1,
			origin: T{1, 0, -3}, dir: T{0, 0, 1},
			wantHit: true, wantT: 2, wantP: T{1, 0, -1}, wantN: T{1, 0, 0}, wantReg: HitRegionCapA,
		},
		{
			// Ray on the shaft surface running parallel to the axis touches at t == 0.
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
	nan := float32(stdmath.NaN())
	inf := float32(stdmath.Inf(1))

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
			switch tt.name {
			case "zero length axis is a sphere":
				hit, ok := tt.capsule.IntersectRay(&tt.origin, &tt.dir)
				if !ok {
					t.Fatal("expected sphere hit for zero-length axis")
				}
				if hit.Region != HitRegionCapA {
					t.Errorf("expected HitRegionCapA for degenerate sphere, got %d", hit.Region)
				}
				if !approx32(hit.T, 2, 1e-6) {
					t.Errorf("expected t=2, got %v", hit.T)
				}
				if !vecApprox32(hit.Point, T{1, 0, -1}, 1e-6) {
					t.Errorf("unexpected hit point %v", hit.Point)
				}
				if !vecApprox32(hit.Normal, T{1, 0, 0}, 1e-6) {
					t.Errorf("unexpected normal %v", hit.Normal)
				}
			default:
				if hit, ok := tt.capsule.IntersectRay(&tt.origin, &tt.dir); ok {
					t.Errorf("expected no hit, got %+v", hit)
				}
			}
		})
	}
}

// TestCapsuleIntersectParity replays scenarios through both the float32 and
// float64 implementations and requires matching t, point, normal and region.
func TestCapsuleIntersectParity(t *testing.T) {
	type scenario struct {
		capsule64 f64.Capsule
		origin64  f64.T
		dir64     f64.T
		capsule32 Capsule
		origin32  T
		dir32     T
	}

	zCapsule32 := Capsule{A: T{0, 0, -1}, B: T{0, 0, 1}, Radius: 1}
	zCapsule64 := f64.Capsule{A: f64.T{0, 0, -1}, B: f64.T{0, 0, 1}, Radius: 1}

	scenarios := []scenario{
		{
			capsule64: zCapsule64, origin64: f64.T{3, 0, 0}, dir64: f64.T{-1, 0, 0},
			capsule32: zCapsule32, origin32: T{3, 0, 0}, dir32: T{-1, 0, 0},
		},
		{
			capsule64: zCapsule64, origin64: f64.T{0, 3, -3}, dir64: f64.T{0, -1, 1},
			capsule32: zCapsule32, origin32: T{0, 3, -3}, dir32: T{0, -1, 1},
		},
		{
			capsule64: zCapsule64, origin64: f64.T{0.5, 0, 0}, dir64: f64.T{0, 0, 1},
			capsule32: zCapsule32, origin32: T{0.5, 0, 0}, dir32: T{0, 0, 1},
		},
		{
			capsule64: zCapsule64, origin64: f64.T{2, 0, 2}, dir64: f64.T{-1, 0, -1},
			capsule32: zCapsule32, origin32: T{2, 0, 2}, dir32: T{-1, 0, -1},
		},
		{
			capsule64: f64.Capsule{A: f64.T{1, 2, 3}, B: f64.T{4, -1, 2}, Radius: 0.7},
			origin64:  f64.T{5, 5, 5}, dir64: f64.T{-1, -2, -1},
			capsule32: Capsule{A: T{1, 2, 3}, B: T{4, -1, 2}, Radius: 0.7},
			origin32:  T{5, 5, 5}, dir32: T{-1, -2, -1},
		},
		{
			capsule64: f64.Capsule{A: f64.T{0, 0, 0}, B: f64.T{0, 0, 0}, Radius: 1},
			origin64:  f64.T{3, 0, 0}, dir64: f64.T{-1, 0, 0},
			capsule32: Capsule{A: Zero, B: Zero, Radius: 1},
			origin32:  T{3, 0, 0}, dir32: T{-1, 0, 0},
		},
	}

	for i, s := range scenarios {
		h64, ok64 := s.capsule64.IntersectRay(&s.origin64, &s.dir64)
		h32, ok32 := s.capsule32.IntersectRay(&s.origin32, &s.dir32)
		if ok64 != ok32 {
			t.Fatalf("scenario %d: hit mismatch f64=%v f32=%v", i, ok64, ok32)
		}
		if !ok64 {
			continue
		}
		if !approx32(h32.T, float32(h64.T), 1e-6) {
			t.Errorf("scenario %d: t mismatch f64=%v f32=%v", i, h64.T, h32.T)
		}
		for k := 0; k < 3; k++ {
			if !approx32(h32.Point[k], float32(h64.Point[k]), 1e-6) {
				t.Errorf("scenario %d: point[%d] mismatch f64=%v f32=%v", i, k, h64.Point[k], h32.Point[k])
			}
			if !approx32(h32.Normal[k], float32(h64.Normal[k]), 1e-6) {
				t.Errorf("scenario %d: normal[%d] mismatch f64=%v f32=%v", i, k, h64.Normal[k], h32.Normal[k])
			}
		}
		if HitRegion(h64.Region) != h32.Region {
			t.Errorf("scenario %d: region mismatch f64=%d f32=%d", i, h64.Region, h32.Region)
		}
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
		eps = 1e-6
	}
	if !approx32(hit.T, tt.wantT, eps) {
		t.Errorf("t: got %v want %v", hit.T, tt.wantT)
	}
	if !vecApprox32(hit.Point, tt.wantP, eps) {
		t.Errorf("point: got %v want %v", hit.Point, tt.wantP)
	}
	if !vecApprox32(hit.Normal, tt.wantN, eps) {
		t.Errorf("normal: got %v want %v", hit.Normal, tt.wantN)
	}
	if nLen := hit.Normal.Length(); !approx32(nLen, 1, eps) {
		t.Errorf("normal not unit length: %v (len %v)", hit.Normal, nLen)
	}
	if hit.Region != tt.wantReg {
		t.Errorf("region: got %d want %d", hit.Region, tt.wantReg)
	}
	// The returned point must lie on the ray: Point == Origin + T*Direction.
	rayPoint := T{
		tt.origin[0] + hit.T*tt.dir[0],
		tt.origin[1] + hit.T*tt.dir[1],
		tt.origin[2] + hit.T*tt.dir[2],
	}
	if !vecApprox32(hit.Point, rayPoint, eps) {
		t.Errorf("point %v is not on the ray %v", hit.Point, rayPoint)
	}
	if hit.T < 0 {
		t.Errorf("t must be non-negative, got %v", hit.T)
	}
}

func approx32(a, b, eps float32) bool {
	return math.Abs(a-b) <= eps
}

func vecApprox32(a, b T, eps float32) bool {
	return approx32(a[0], b[0], eps) && approx32(a[1], b[1], eps) && approx32(a[2], b[2], eps)
}
