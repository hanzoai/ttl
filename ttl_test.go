// Copyright 2026 Hanzo AI Inc. All rights reserved.
// Licensed under the Apache License, Version 2.0.

package ttl

import (
	"context"
	"errors"
	"strconv"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestCacheBasicAndLRU(t *testing.T) {
	c := New[string, int](2, time.Minute)
	if v, ok := c.Get("missing"); ok || v != 0 {
		t.Fatalf("missing Get = (%v, %v), want (0, false)", v, ok)
	}
	c.Set("a", 1)
	c.Set("b", 2)
	if c.Len() != 2 {
		t.Fatalf("Len = %d, want 2", c.Len())
	}
	// Access "a" so "b" becomes LRU.
	if v, ok := c.Get("a"); !ok || v != 1 {
		t.Fatalf("Get(a) = (%v, %v), want (1, true)", v, ok)
	}
	// Peek("b") must not promote "b".
	if v, ok := c.Peek("b"); !ok || v != 2 {
		t.Fatalf("Peek(b) = (%v, %v), want (2, true)", v, ok)
	}
	if _, ok := c.Peek("missing"); ok {
		t.Fatal("Peek(missing) should be false")
	}
	// Inserting "c" evicts "b".
	c.Set("c", 3)
	if _, ok := c.Get("b"); ok {
		t.Fatal("expected b to be evicted")
	}
	if v, ok := c.Get("a"); !ok || v != 1 {
		t.Fatalf("Get(a) after eviction = (%v, %v), want (1, true)", v, ok)
	}
	// Overwriting existing key keeps capacity intact.
	c.Set("a", 10)
	if v, ok := c.Get("a"); !ok || v != 10 || c.Len() != 2 {
		t.Fatalf("overwrite a: (%v, %v) len=%d", v, ok, c.Len())
	}
	c.Delete("a")
	if _, ok := c.Get("a"); ok || c.Len() != 1 {
		t.Fatalf("after Delete(a): len=%d", c.Len())
	}
	c.Clear()
	if c.Len() != 0 {
		t.Fatalf("after Clear: len=%d", c.Len())
	}
}

func TestCacheExpiryAndPurge(t *testing.T) {
	now := time.Unix(1_700_000_000, 0)
	c := New[string, string](2, 10*time.Second)
	c.now = func() time.Time { return now }

	c.Set("short", "v1")
	c.SetWithTTL("forever", "v2", 0)

	now = now.Add(11 * time.Second)
	if _, ok := c.Peek("short"); ok {
		t.Fatal("expected short to be expired on Peek")
	}
	if v, ok := c.Get("forever"); !ok || v != "v2" {
		t.Fatalf("forever = (%q, %v), want (v2, true)", v, ok)
	}

	c.SetWithTTL("exp1", "x", 5*time.Second)
	c.SetWithTTL("exp2", "y", 5*time.Second)
	now = now.Add(6 * time.Second)
	// Capacity eviction reclaims expired tail first.
	c.SetWithTTL("fresh", "z", time.Minute)
	if v, ok := c.Get("fresh"); !ok || v != "z" {
		t.Fatalf("fresh = (%q, %v)", v, ok)
	}
	if _, ok := c.Get("exp2"); ok {
		t.Fatal("expected exp2 to expire on Get")
	}

	c.SetWithTTL("p1", "1", time.Second)
	c.SetWithTTL("p2", "2", time.Second)
	now = now.Add(2 * time.Second)
	if n := c.PurgeExpired(); n != 2 {
		t.Fatalf("PurgeExpired = %d, want 2", n)
	}
}

func TestCacheDefaultBound(t *testing.T) {
	c := New[int, int](0, 0)
	if c.maxEntries != DefaultMaxEntries {
		t.Fatalf("maxEntries = %d, want %d", c.maxEntries, DefaultMaxEntries)
	}
	c.Set(1, 42)
	if v, ok := c.Get(1); !ok || v != 42 {
		t.Fatalf("Get(1) = (%d, %v), want (42, true)", v, ok)
	}
}

func TestGetOrDoSingleflightAndCancel(t *testing.T) {
	now := time.Unix(1_700_000_000, 0)
	var mu sync.Mutex
	c := New[string, string](16, 10*time.Second)
	c.now = func() time.Time {
		mu.Lock()
		defer mu.Unlock()
		return now
	}

	var calls atomic.Int32
	started := make(chan struct{})
	release := make(chan struct{})

	const goroutines = 12
	var wg sync.WaitGroup
	errs := make(chan error, goroutines)
	for range goroutines {
		wg.Add(1)
		go func() {
			defer wg.Done()
			v, err := c.GetOrDo(context.Background(), "k1", func(ctx context.Context) (string, error) {
				if calls.Add(1) == 1 {
					close(started)
				}
				<-release
				return "computed", nil
			})
			if err != nil || v != "computed" {
				errs <- errors.New("unexpected result: " + v)
			}
		}()
	}

	<-started
	// Also test a waiter that cancels its own context while in-flight.
	cctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := c.GetOrDo(cctx, "k1", func(context.Context) (string, error) {
		t.Error("waiter should not run fn")
		return "", nil
	}); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled waiter err = %v, want context.Canceled", err)
	}

	close(release)
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Fatal(err)
	}
	if got := calls.Load(); got != 1 {
		t.Fatalf("singleflight calls = %d, want 1", got)
	}

	// Hit path must not invoke fn.
	v, err := c.GetOrDo(context.Background(), "k1", func(context.Context) (string, error) {
		t.Fatal("cached hit should not call fn")
		return "", nil
	})
	if err != nil || v != "computed" {
		t.Fatalf("cached hit = (%q, %v)", v, err)
	}

	// Errors are never cached.
	boom := errors.New("upstream error")
	if _, err := c.GetOrDo(context.Background(), "k-err", func(context.Context) (string, error) {
		return "", boom
	}); !errors.Is(err, boom) {
		t.Fatalf("error propagation = %v, want %v", err, boom)
	}
	if _, ok := c.Get("k-err"); ok {
		t.Fatal("failed load must not be cached")
	}

	// Expired entry triggers reload cleanly.
	mu.Lock()
	now = now.Add(20 * time.Second)
	mu.Unlock()
	v, err = c.GetOrDo(context.Background(), "k1", func(context.Context) (string, error) {
		return "reloaded", nil
	})
	if err != nil || v != "reloaded" {
		t.Fatalf("reload after expiry = (%q, %v)", v, err)
	}

	// Existing entry overwritten via GetOrDo when expired vs live (race check).
	c.Set("k2", "old")
	mu.Lock()
	now = now.Add(20 * time.Second)
	mu.Unlock()
	v, err = c.GetOrDoWithTTL(context.Background(), "k2", time.Minute, func(context.Context) (string, error) {
		c.Set("k2", "concurrent")
		return "winner", nil
	})
	if err != nil || v != "winner" {
		t.Fatalf("overwrite path = (%q, %v)", v, err)
	}
}

func BenchmarkCacheGetHit(b *testing.B) {
	c := New[string, int](1024, time.Minute)
	c.Set("hot", 42)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, _ = c.Get("hot")
	}
}

func BenchmarkCacheSet(b *testing.B) {
	c := New[int, int](1024, time.Minute)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		c.Set(i%2048, i)
	}
}

func BenchmarkCacheGetOrDoHit(b *testing.B) {
	c := New[string, string](1024, time.Minute)
	c.Set("k", "v")
	ctx := context.Background()
	fn := func(context.Context) (string, error) { return "v", nil }
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, _ = c.GetOrDo(ctx, "k", fn)
	}
}

func TestCacheConcurrentRace(t *testing.T) {
	c := New[string, int](64, 50*time.Millisecond)
	var wg sync.WaitGroup
	for g := range 8 {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for i := range 200 {
				k := strconv.Itoa((id*31 + i) % 100)
				c.Set(k, i)
				_, _ = c.Get(k)
				if i%10 == 0 {
					c.Delete(k)
				}
				if i%25 == 0 {
					c.PurgeExpired()
				}
			}
		}(g)
	}
	wg.Wait()
	if c.Len() > 64 {
		t.Fatalf("Len = %d exceeded bound 64", c.Len())
	}
}

// joinCtx reports when GetOrDo starts waiting on it, so a test knows the
// caller has joined a fetch already in flight.
type joinCtx struct {
	context.Context
	once   sync.Once
	joined chan struct{}
}

func newJoinCtx() *joinCtx {
	return &joinCtx{Context: context.Background(), joined: make(chan struct{})}
}

func (c *joinCtx) Done() <-chan struct{} {
	c.once.Do(func() { close(c.joined) })
	return c.Context.Done()
}

// joinFlight makes one caller wait on the flight that lead starts, lets end
// finish that flight, and returns what the waiting caller got.
func joinFlight(t *testing.T, lead func(c *Cache[string, string], started chan<- struct{}), end func()) (string, error) {
	t.Helper()
	c := New[string, string](10, time.Minute)
	started := make(chan struct{})
	go lead(c, started)
	<-started

	type result struct {
		val string
		err error
	}
	got := make(chan result, 1)
	ctx := newJoinCtx()
	go func() {
		v, err := c.GetOrDo(ctx, "k", func(context.Context) (string, error) { return "mine", nil })
		got <- result{v, err}
	}()
	<-ctx.joined
	end()
	select {
	case r := <-got:
		return r.val, r.err
	case <-time.After(5 * time.Second):
		t.Fatal("the waiting caller never returned")
		return "", nil
	}
}

func TestGetOrDoWaiterSurvivesAnotherCallersCancel(t *testing.T) {
	leaderCtx, cancel := context.WithCancel(context.Background())
	val, err := joinFlight(t, func(c *Cache[string, string], started chan<- struct{}) {
		_, _ = c.GetOrDo(leaderCtx, "k", func(ctx context.Context) (string, error) {
			close(started)
			<-ctx.Done()
			// Callers often replace the context error, so it cannot be matched.
			return "", errors.New("upstream unavailable")
		})
	}, cancel)
	if val != "mine" || err != nil {
		t.Fatalf("waiter got %q, %v; want its own fetch", val, err)
	}
}

func TestGetOrDoWaiterSurvivesAnotherCallersPanic(t *testing.T) {
	release := make(chan struct{})
	val, err := joinFlight(t, func(c *Cache[string, string], started chan<- struct{}) {
		defer func() { _ = recover() }()
		_, _ = c.GetOrDo(context.Background(), "k", func(context.Context) (string, error) {
			close(started)
			<-release
			panic("boom")
		})
	}, func() { close(release) })
	if val != "mine" || err != nil {
		t.Fatalf("waiter got %q, %v; want its own fetch", val, err)
	}
}

func TestGetOrDoSharesAnOrdinaryError(t *testing.T) {
	release := make(chan struct{})
	want := errors.New("not found")
	_, err := joinFlight(t, func(c *Cache[string, string], started chan<- struct{}) {
		_, _ = c.GetOrDo(context.Background(), "k", func(context.Context) (string, error) {
			close(started)
			<-release
			return "", want
		})
	}, func() { close(release) })
	if !errors.Is(err, want) {
		t.Fatalf("waiter err = %v, want the shared error", err)
	}
}

func TestGetOrDoDoesNotUndoAnInvalidation(t *testing.T) {
	for _, tc := range []struct {
		name       string
		invalidate func(*Cache[string, string])
		want       string
	}{
		{"Delete", func(c *Cache[string, string]) { c.Delete("k") }, "fresh"},
		{"Clear", func(c *Cache[string, string]) { c.Clear() }, "fresh"},
		{"Set", func(c *Cache[string, string]) { c.Set("k", "set") }, "set"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := New[string, string](10, time.Minute)
			fetch := func(val string) string {
				v, err := c.GetOrDo(context.Background(), "k", func(context.Context) (string, error) { return val, nil })
				if err != nil {
					t.Error(err)
				}
				return v
			}
			// Invalidate while the first fetch holds the old value, and let
			// a second fetch finish before the first one returns.
			_, err := c.GetOrDo(context.Background(), "k", func(context.Context) (string, error) {
				tc.invalidate(c)
				if v := within(t, func() string { return fetch("fresh") }); v != tc.want {
					t.Errorf("a caller after %s got %q, want %q", tc.name, v, tc.want)
				}
				return "stale", nil
			})
			if err != nil {
				t.Fatal(err)
			}
			if v, _ := c.Get("k"); v != tc.want {
				t.Fatalf("cache holds %q after %s, want %q", v, tc.name, tc.want)
			}
		})
	}
}

// within fails the test instead of hanging when fn blocks.
func within(t *testing.T, fn func() string) string {
	t.Helper()
	got := make(chan string, 1)
	go func() { got <- fn() }()
	select {
	case v := <-got:
		return v
	case <-time.After(2 * time.Second):
		t.Error("blocked on the invalidated fetch")
		return ""
	}
}
