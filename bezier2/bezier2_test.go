package bezier2

import (
	"errors"
	"math"
	"testing"

	bezier2f64 "github.com/ungerik/go3d/float64/bezier2"
	vec2f64 "github.com/ungerik/go3d/float64/vec2"
	"github.com/ungerik/go3d/vec2"
)

func TestPoint(t *testing.T) {
	b := T{vec2.T{0, 0}, vec2.T{1, 1}, vec2.T{2, 1}, vec2.T{3, 0}}
	if got, want := b.Point(0), (vec2.T{0, 0}); got != want {
		t.Errorf("cubic bezier point at t=0 failed, got %v, want %v", got, want)
	}
	if got, want := b.Point(1), (vec2.T{3, 0}); got != want {
		t.Errorf("cubic bezier point at t=1 failed, got %v, want %v", got, want)
	}
	if got, want := b.Point(0.5), (vec2.T{1.5, 0.75}); got != want {
		t.Errorf("cubic bezier point at t=0.5 failed, got %v, want %v", got, want)
	}
}

func TestClosestPointLine(t *testing.T) {
	b := T{vec2.T{0, 0}, vec2.T{1, 0}, vec2.T{2, 0}, vec2.T{3, 0}}
	gotT, gotPoint, gotDist, err := b.ClosestPoint(&vec2.T{1.5, 2})
	if err != nil {
		t.Fatalf("ClosestPoint failed: %v", err)
	}
	const tol = 1e-4
	if want := float32(0.5); float32(math.Abs(float64(gotT-want))) > tol {
		t.Errorf("closest point parameter, got %v, want %v", gotT, want)
	}
	if want := (vec2.T{1.5, 0}); !vecApproxEqual(gotPoint, want, tol) {
		t.Errorf("closest point, got %v, want %v", gotPoint, want)
	}
	if want := float32(2.0); float32(math.Abs(float64(gotDist-want))) > tol {
		t.Errorf("closest point distance, got %v, want %v", gotDist, want)
	}
}

func TestClosestPointEndPoints(t *testing.T) {
	b := T{vec2.T{0, 0}, vec2.T{1, 0}, vec2.T{2, 0}, vec2.T{3, 0}}
	gotT, gotPoint, gotDist, err := b.ClosestPoint(&vec2.T{5, 0})
	if err != nil {
		t.Fatalf("ClosestPoint failed: %v", err)
	}
	if gotT != 1 || gotPoint != (vec2.T{3, 0}) || gotDist != 2 {
		t.Errorf("closest to (5,0): got t=%v p=%v d=%v, want t=1 p=(3,0) d=2", gotT, gotPoint, gotDist)
	}
	gotT, gotPoint, gotDist, err = b.ClosestPoint(&vec2.T{-1, 0})
	if err != nil {
		t.Fatalf("ClosestPoint failed: %v", err)
	}
	if gotT != 0 || gotPoint != (vec2.T{0, 0}) || gotDist != 1 {
		t.Errorf("closest to (-1,0): got t=%v p=%v d=%v, want t=0 p=(0,0) d=1", gotT, gotPoint, gotDist)
	}
}

// TestClosestPointGlobalMinimum uses a curve where the first local minimum
// of the distance (near t=0.259, distance ~0.347) is not the global one
// (near t=0.790, distance ~0.00654).
func TestClosestPointGlobalMinimum(t *testing.T) {
	b := T{vec2.T{-1, 0}, vec2.T{1, 2}, vec2.T{-1, 2}, vec2.T{1, 0}}
	q := vec2.T{0.2, 1}
	gotT, gotPoint, gotDist, err := b.ClosestPoint(&q)
	if err != nil {
		t.Fatalf("ClosestPoint failed: %v", err)
	}
	const tol = 1e-4
	if want := float32(0.789619254734); math.Abs(float64(gotT-want)) > tol {
		t.Errorf("closest point parameter, got %v, want %v", gotT, want)
	}
	if want := (vec2.T{0.19434451228292132, 0.9967241237250482}); !vecApproxEqual(gotPoint, want, tol) {
		t.Errorf("closest point, got %v, want %v", gotPoint, want)
	}
	if want := float32(0.006535740714); math.Abs(float64(gotDist-want)) > tol {
		t.Errorf("closest point distance, got %v, want %v", gotDist, want)
	}
	if gotT < 0.5 {
		t.Errorf("returned the first local minimum at t=%v instead of the global one", gotT)
	}
	// Cross-check against dense sampling: no sampled point may be
	// noticeably closer than the returned one.
	const n = 10000
	for i := 0; i <= n; i++ {
		p := b.Point(float32(i) / n)
		if d := p.Sub(&q).Length(); d < gotDist-1e-3 {
			t.Fatalf("sampled point at t=%v is closer: %v < %v", float32(i)/n, d, gotDist)
		}
	}
}

// TestClosestPointEquidistantMinima uses a symmetric curve and query point
// with two equally close minima; the one with the smaller t must win.
func TestClosestPointEquidistantMinima(t *testing.T) {
	b := T{vec2.T{0, 0}, vec2.T{1, 1}, vec2.T{2, 1}, vec2.T{3, 0}}
	q := vec2.T{1.5, -1}
	gotT, _, gotDist, err := b.ClosestPoint(&q)
	if err != nil {
		t.Fatalf("ClosestPoint failed: %v", err)
	}
	const tol = 1e-4
	wantT := float32((1 - 1/math.Sqrt(3)) / 2)
	if math.Abs(float64(gotT-wantT)) > tol {
		t.Errorf("closest point parameter, got %v, want %v (the smaller of the two symmetric minima)", gotT, wantT)
	}
	if want := float32(math.Sqrt(3)); math.Abs(float64(gotDist-want)) > tol {
		t.Errorf("closest point distance, got %v, want %v", gotDist, want)
	}
}

func TestClosestPointDegenerate(t *testing.T) {
	// All control points coincide.
	b := T{vec2.T{2, 3}, vec2.T{2, 3}, vec2.T{2, 3}, vec2.T{2, 3}}
	gotT, gotPoint, gotDist, err := b.ClosestPoint(&vec2.T{5, 7})
	if err != nil {
		t.Fatalf("ClosestPoint failed: %v", err)
	}
	if gotT != 0 || gotPoint != (vec2.T{2, 3}) || gotDist != 5 {
		t.Errorf("degenerate curve: got t=%v p=%v d=%v, want t=0 p=(2,3) d=5", gotT, gotPoint, gotDist)
	}
	// Query point on the degenerate curve.
	_, _, gotDist, err = b.ClosestPoint(&vec2.T{2, 3})
	if err != nil {
		t.Fatalf("ClosestPoint failed: %v", err)
	}
	if gotDist != 0 {
		t.Errorf("degenerate curve on query: got d=%v, want 0", gotDist)
	}
}

func TestClosestPointNonFinite(t *testing.T) {
	b := T{vec2.T{0, 0}, vec2.T{1, 0}, vec2.T{2, 0}, vec2.T{3, 0}}
	queries := []vec2.T{
		{float32(math.NaN()), 0},
		{0, float32(math.NaN())},
		{float32(math.Inf(1)), 0},
		{0, float32(math.Inf(-1))},
	}
	for _, q := range queries {
		if _, _, _, err := b.ClosestPoint(&q); !errors.Is(err, ErrNonFinite) {
			t.Errorf("query %v: got err=%v, want ErrNonFinite", q, err)
		}
	}
	for _, bad := range []vec2.T{{float32(math.NaN()), 0}, {float32(math.Inf(-1)), 0}} {
		curve := T{vec2.T{0, 0}, bad, vec2.T{2, 0}, vec2.T{3, 0}}
		if _, _, _, err := curve.ClosestPoint(&vec2.T{1, 1}); !errors.Is(err, ErrNonFinite) {
			t.Errorf("control point %v: got err=%v, want ErrNonFinite", bad, err)
		}
	}
	// A non-finite tolerance falls back to the default precision.
	if _, _, _, err := ClosestPoint(&b.P0, &b.P1, &b.P2, &b.P3, &vec2.T{1.5, 2}, float32(math.NaN())); err != nil {
		t.Errorf("NaN tolerance: got err=%v, want nil", err)
	}
}

func TestClosestPointExtremeCoordinates(t *testing.T) {
	// MaxFloat32 control points: must not fail or produce NaN.
	huge := T{vec2.T{-math.MaxFloat32, 0}, vec2.T{0, 0}, vec2.T{0, 0}, vec2.T{math.MaxFloat32, 0}}
	gotT, _, gotDist, err := huge.ClosestPoint(&vec2.T{0, 0})
	if err != nil {
		t.Fatalf("ClosestPoint failed: %v", err)
	}
	if gotT < 0 || gotT > 1 {
		t.Errorf("max coordinates: t=%v out of [0,1]", gotT)
	}
	if math.IsNaN(float64(gotDist)) {
		t.Errorf("max coordinates: distance is NaN")
	}
	// A scaled-down version of the line test.
	const tiny = 1e-30
	b := T{vec2.T{0, 0}, vec2.T{tiny, 0}, vec2.T{2 * tiny, 0}, vec2.T{3 * tiny, 0}}
	gotT, _, gotDist, err = b.ClosestPoint(&vec2.T{1.5 * tiny, 2 * tiny})
	if err != nil {
		t.Fatalf("ClosestPoint failed: %v", err)
	}
	if math.Abs(float64(gotT-0.5)) > 1e-4 {
		t.Errorf("tiny coordinates: got t=%v, want 0.5", gotT)
	}
	if rel := math.Abs(float64(gotDist-2*tiny)) / (2 * tiny); rel > 1e-4 {
		t.Errorf("tiny coordinates: got d=%v, want %v (rel err %v)", gotDist, 2*tiny, rel)
	}
}

// TestClosestPointFloat64Consistency checks that the float32 and float64
// packages return matching results within float32 precision.
func TestClosestPointFloat64Consistency(t *testing.T) {
	curves := []T{
		{vec2.T{0, 0}, vec2.T{1, 0}, vec2.T{2, 0}, vec2.T{3, 0}},
		{vec2.T{-1, 0}, vec2.T{1, 2}, vec2.T{-1, 2}, vec2.T{1, 0}},
		{vec2.T{0, 0}, vec2.T{1, 1}, vec2.T{2, 1}, vec2.T{3, 0}},
	}
	queries := []vec2.T{
		{1.5, 2},
		{0.2, 1},
		{1.5, -1},
		{5, 0},
	}
	const tol = 1e-4
	for _, c := range curves {
		c64 := bezier2f64.T{
			P0: vec2f64.T{float64(c.P0[0]), float64(c.P0[1])},
			P1: vec2f64.T{float64(c.P1[0]), float64(c.P1[1])},
			P2: vec2f64.T{float64(c.P2[0]), float64(c.P2[1])},
			P3: vec2f64.T{float64(c.P3[0]), float64(c.P3[1])},
		}
		for _, q := range queries {
			q64 := vec2f64.T{float64(q[0]), float64(q[1])}
			t32, p32, d32, err32 := c.ClosestPoint(&q)
			t64, p64, d64, err64 := c64.ClosestPoint(&q64)
			if (err32 == nil) != (err64 == nil) {
				t.Fatalf("curve %v query %v: err32=%v err64=%v", c, q, err32, err64)
			}
			if err32 != nil {
				continue
			}
			if math.Abs(float64(t32)-t64) > tol {
				t.Errorf("curve %v query %v: t32=%v t64=%v", c, q, t32, t64)
			}
			if math.Abs(float64(p32[0])-p64[0]) > tol || math.Abs(float64(p32[1])-p64[1]) > tol {
				t.Errorf("curve %v query %v: p32=%v p64=%v", c, q, p32, p64)
			}
			if math.Abs(float64(d32)-d64) > tol {
				t.Errorf("curve %v query %v: d32=%v d64=%v", c, q, d32, d64)
			}
		}
	}
}

func vecApproxEqual(a, b vec2.T, tol float32) bool {
	return math.Abs(float64(a[0]-b[0])) <= float64(tol) &&
		math.Abs(float64(a[1]-b[1])) <= float64(tol)
}
