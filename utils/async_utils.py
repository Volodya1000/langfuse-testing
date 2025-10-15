import asyncio

async def gather_limited(coros, limit=5):
    sem = asyncio.Semaphore(limit)
    async def sem_task(coro):
        async with sem:
            return await coro
    return await asyncio.gather(*(sem_task(c) for c in coros))
