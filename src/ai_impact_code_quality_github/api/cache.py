"""Cache strategy setup redis backend."""

import logging
from typing import Optional

from githubkit.cache import RedisCacheStrategy
from redis import Redis

from ai_impact_code_quality_github.config import Settings, get_settings

logger = logging.getLogger(__name__)


class CacheStrategyError(Exception):
    """Exception raised when cache strategy setup fails."""


def create_cache_strategy(
    settings: Optional[Settings] = None,
) -> Optional[RedisCacheStrategy]:
    """Create cache strategy with Redis backend for persistent caching."""
    try:
        config = settings or get_settings()

        if not config.github.cache_enabled:
            logger.debug("Cache strategy disabled in configuration")
            return None

        redis_config = config.redis

        logger.info(
            "Creating Redis cache strategy at %s:%s",
            redis_config.host,
            redis_config.port,
        )

        redis_client = Redis(
            host=redis_config.host,
            port=redis_config.port,
            db=redis_config.db,
            password=redis_config.password,
            decode_responses=True,
            socket_connect_timeout=2,
        )

        # Verify connectivity eagerly: Redis is only an optional fast layer on
        # top of the permanent disk cache, so an unreachable server must degrade
        # gracefully (return None) rather than fail later at request time.
        try:
            redis_client.ping()
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Redis unreachable (%s); falling back to disk cache only", exc
            )
            return None

        logger.info(
            "Cache strategy created with prefix: %s",
            redis_config.cache_prefix,
        )

        return RedisCacheStrategy(
            client=redis_client,
            prefix=redis_config.cache_prefix,
        )

    except Exception as e:
        logger.error("Failed to create cache strategy: %s", e)
        msg = "Cannot setup cache strategy"
        raise CacheStrategyError(msg) from e
