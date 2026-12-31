// Copyright 2026 Hanzo AI Inc. All rights reserved.
// Licensed under the Apache License, Version 2.0.

// Package ttl provides a zero-dependency, concurrency-safe, bounded generic
// TTL + LRU cache with built-in per-key singleflight deduplication and zero
// background janitor goroutines.
package ttl

import (
	"container/list"
	"context"
	"sync"
	"time"
)

// DefaultMaxEntries is applied whenever New is called with maxEntries <= 0,
// guaranteeing every cache has a hard upper bound against unbounded memory growth.
const DefaultMaxEntries = 10_000

type entry[K comparable, V any] struct {
	key       K
	val       V
	expiresAt time.Time // zero means no expiry
}

type flight[V any] struct {
	done chan struct{}
	val  V
	err  error
	// abandoned means the fetch ended for a reason private to the caller that
	// ran it, so its outcome is not an answer for anyone else.
	abandoned bool
}

// Cache is a concurrency-safe, bounded LRU cache with per-entry TTL expiration
// and singleflight coalescing via GetOrDo. It spawns zero background goroutines:
// expired items are evicted lazily on read and during capacity-bounded writes,
// or explicitly via PurgeExpired.
type Cache[K comparable, V any] struct {
	mu         sync.Mutex
	maxEntries int
	defaultTTL time.Duration
	now        func() time.Time

	items   map[K]*list.Element
	order   *list.List // front = most recently used, back = least recently used
	flights map[K]*flight[V]
}

// New creates a bounded TTL+LRU cache holding at most maxEntries items.
// If maxEntries <= 0, DefaultMaxEntries is used so caches are always bounded.
// If defaultTTL <= 0, entries added via Set do not expire unless SetWithTTL is used.
func New[K comparable, V any](maxEntries int, defaultTTL time.Duration) *Cache[K, V] {
	if maxEntries <= 0 {
		maxEntries = DefaultMaxEntries
	}
	return &Cache[K, V]{
		maxEntries: maxEntries,
		defaultTTL: defaultTTL,
		now:        time.Now,
		items:      make(map[K]*list.Element, min(maxEntries, 256)),
		order:      list.New(),
	}
}

// Get returns the cached value for k if present and unexpired, promoting k to
// the most-recently-used position. Expired entries are lazily removed.
func (c *Cache[K, V]) Get(k K) (V, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()

	elem, ok := c.items[k]
	if !ok {
		var zero V
		return zero, false
	}
	e := elem.Value.(*entry[K, V])
	if !e.expiresAt.IsZero() && !c.now().Before(e.expiresAt) {
		c.removeElementLocked(elem)
		var zero V
		return zero, false
	}
	c.order.MoveToFront(elem)
	return e.val, true
}

// Peek returns the cached value for k if present and unexpired without updating
// LRU recency order.
func (c *Cache[K, V]) Peek(k K) (V, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()

	elem, ok := c.items[k]
	if !ok {
		var zero V
		return zero, false
	}
	e := elem.Value.(*entry[K, V])
	if !e.expiresAt.IsZero() && !c.now().Before(e.expiresAt) {
		c.removeElementLocked(elem)
		var zero V
		return zero, false
	}
	return e.val, true
}

// Set stores v under k using the cache's defaultTTL.
func (c *Cache[K, V]) Set(k K, v V) {
	c.SetWithTTL(k, v, c.defaultTTL)
}

// SetWithTTL stores v under k with an explicit ttl (<= 0 means no expiry).
// If the cache is at capacity, expired entries at the LRU tail are reclaimed
// first, followed by the least-recently-used entry. A GetOrDo fetch already in
// flight for k does not overwrite v.
func (c *Cache[K, V]) SetWithTTL(k K, v V, ttl time.Duration) {
	c.mu.Lock()
	defer c.mu.Unlock()

	var exp time.Time
	if ttl > 0 {
		exp = c.now().Add(ttl)
	}
	delete(c.flights, k)
	if elem, ok := c.items[k]; ok {
		e := elem.Value.(*entry[K, V])
		e.val = v
		e.expiresAt = exp
		c.order.MoveToFront(elem)
		return
	}

	c.evictIfFullLocked()
	e := &entry[K, V]{key: k, val: v, expiresAt: exp}
	c.items[k] = c.order.PushFront(e)
}

// Delete removes k from the cache if present. A GetOrDo fetch already in flight
// for k still answers the callers waiting on it, but is not cached.
func (c *Cache[K, V]) Delete(k K) {
	c.mu.Lock()
	defer c.mu.Unlock()

	delete(c.flights, k)
	if elem, ok := c.items[k]; ok {
		c.removeElementLocked(elem)
	}
}

// Clear removes all entries from the cache. As with Delete, fetches already in
// flight are not cached.
func (c *Cache[K, V]) Clear() {
	c.mu.Lock()
	defer c.mu.Unlock()

	clear(c.flights)
	clear(c.items)
	c.order.Init()
}

// Len returns the number of entries currently stored (including not-yet-purged expired items).
func (c *Cache[K, V]) Len() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return len(c.items)
}

// PurgeExpired removes all expired entries and returns how many were removed.
func (c *Cache[K, V]) PurgeExpired() int {
	c.mu.Lock()
	defer c.mu.Unlock()

	now := c.now()
	removed := 0
	for elem := c.order.Back(); elem != nil; {
		prev := elem.Prev()
		e := elem.Value.(*entry[K, V])
		if !e.expiresAt.IsZero() && !now.Before(e.expiresAt) {
			c.removeElementLocked(elem)
			removed++
		}
		elem = prev
	}
	return removed
}

// GetOrDo returns the cached value for k if present and unexpired; otherwise it
// coalesces concurrent callers for the same k so fn runs once, caches the
// successful result under defaultTTL, and shares the result with all waiters.
// If the caller running fn is canceled or panics, a waiter runs its own fn.
func (c *Cache[K, V]) GetOrDo(ctx context.Context, k K, fn func(context.Context) (V, error)) (V, error) {
	return c.GetOrDoWithTTL(ctx, k, c.defaultTTL, fn)
}

// GetOrDoWithTTL is like GetOrDo but caches the computed value with ttl.
func (c *Cache[K, V]) GetOrDoWithTTL(ctx context.Context, k K, ttl time.Duration, fn func(context.Context) (V, error)) (V, error) {
	c.mu.Lock()
	if elem, ok := c.items[k]; ok {
		e := elem.Value.(*entry[K, V])
		if e.expiresAt.IsZero() || c.now().Before(e.expiresAt) {
			c.order.MoveToFront(elem)
			val := e.val
			c.mu.Unlock()
			return val, nil
		}
		c.removeElementLocked(elem)
	}
	if f, ok := c.flights[k]; ok {
		c.mu.Unlock()
		select {
		case <-f.done:
			if f.abandoned {
				return c.GetOrDoWithTTL(ctx, k, ttl, fn)
			}
			return f.val, f.err
		case <-ctx.Done():
			var zero V
			return zero, ctx.Err()
		}
	}
	f := &flight[V]{done: make(chan struct{})}
	if c.flights == nil {
		c.flights = make(map[K]*flight[V])
	}
	c.flights[k] = f
	c.mu.Unlock()

	var (
		val V
		err error
	)
	completed := false
	defer func() {
		f.val = val
		f.err = err
		// fn may wrap or replace the context error, so ask the context.
		f.abandoned = !completed || (err != nil && ctx.Err() != nil)
		c.mu.Lock()
		// Delete, Clear and Set drop the flight: its value is out of date.
		current := c.flights[k] == f
		if current && completed && err == nil {
			var exp time.Time
			if ttl > 0 {
				exp = c.now().Add(ttl)
			}
			if elem, ok := c.items[k]; ok {
				e := elem.Value.(*entry[K, V])
				e.val = val
				e.expiresAt = exp
				c.order.MoveToFront(elem)
			} else {
				c.evictIfFullLocked()
				c.items[k] = c.order.PushFront(&entry[K, V]{key: k, val: val, expiresAt: exp})
			}
		}
		if current {
			delete(c.flights, k)
		}
		c.mu.Unlock()
		close(f.done)
	}()

	val, err = fn(ctx)
	completed = true
	return val, err
}

func (c *Cache[K, V]) evictIfFullLocked() {
	if len(c.items) < c.maxEntries {
		return
	}
	// First reclaim any expired tail entries (O(1) amortized) before evicting live LRU.
	now := c.now()
	for len(c.items) >= c.maxEntries {
		tail := c.order.Back()
		if tail == nil {
			return
		}
		e := tail.Value.(*entry[K, V])
		if !e.expiresAt.IsZero() && !now.Before(e.expiresAt) {
			c.removeElementLocked(tail)
			continue
		}
		c.removeElementLocked(tail)
		break
	}
}

func (c *Cache[K, V]) removeElementLocked(elem *list.Element) {
	e := elem.Value.(*entry[K, V])
	delete(c.items, e.key)
	c.order.Remove(elem)
}
