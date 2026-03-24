import asyncio
import time

def generate_parameters():
    return ["Grade06","Grade07","Grade08","Grade09","Grade10","Grade11","Grade12","Grade13"]

def cpu_heavy_work(n):
    # synchronous CPU-bound work
    total = 0
    for i in range(n):
        total += i * i
    return total

async def generate_questions(sem, param):
    async with sem:
        start = time.perf_counter()
        # run CPU work in a separate thread so event loop can schedule others
        await asyncio.to_thread(cpu_heavy_work, 10000000)  # adjust size
        elapsed = time.perf_counter() - start
        return f"Batch {param} completed in {elapsed:.3f}s"
    
async def main():
    print(f"Calling from the main ")
    sem = asyncio.Semaphore(value=3)
    tasks =[]

    for params in generate_parameters():
        task = asyncio.create_task(generate_questions(sem, param=params))
        tasks.append(task)

    for future in asyncio.as_completed(tasks):
        result = await future
        if result:
            print(f"At the end: {result}")

if __name__ == '__main__':
    print(f"Before calling main")
    asyncio.run(main=main())
    print(f"After calling main")
