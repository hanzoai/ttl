# hanzo.ai/ttl

Zero-dependency, concurrency-safe, bounded generic TTL + LRU cache for Hanzo Go services.

## Design
- **Always bounded:** O(1) LRU eviction via stdlib `container/list` with `DefaultMaxEntries = 10_000` fallback so unbounded OOM map leaks cannot happen.
- **Zero background goroutines:** Lazy expiration on read + expired-tail reclamation on bounded write + explicit `PurgeExpired()`.
- **Built-in singleflight:** `GetOrDo` / `GetOrDoWithTTL` deduplicate concurrent misses per key while respecting caller `context.Context`.
- **Zero external dependencies:** Pure Go 1.24 standard library.

## Usage

```go
import (
    "context"
    "time"
    "hanzo.ai/ttl"
)

cache := ttl.New[string, Profile](4096, 5*time.Minute)
profile, err := cache.GetOrDo(ctx, orgID, func(ctx context.Context) (Profile, error) {
    return loadProfile(ctx, orgID)
})
```
