
import multiprocessing
import time
import os
import random

# Worker function
def worker(task):
    start_row, rows, B = task

    print(f"Worker PID {os.getpid()} processing rows "
          f"{start_row} to {start_row + len(rows) - 1}")

    result = []

    # Multiply assigned rows of A with B
    for row in rows:
        result_row = []

        for j in range(len(B[0])):
            total = 0

            for k in range(len(B)):
                total += row[k] * B[k][j]

            result_row.append(total)

        result.append(result_row)

    return start_row, result


# Matrix multiplication using one process
def sequential_multiply(A, B):
    result = []

    for row in A:
        result_row = []

        for j in range(len(B[0])):
            total = 0

            for k in range(len(B)):
                total += row[k] * B[k][j]

            result_row.append(total)

        result.append(result_row)

    return result


# Master node
def distributed_multiply(A, B, num_workers):

    tasks = []
    rows_per_worker = len(A) // num_workers
    remainder = len(A) % num_workers
    start = 0

    # Divide matrix A among workers
    for i in range(num_workers):
        count = rows_per_worker + (1 if i < remainder else 0)

        if count == 0:
            continue

        rows = A[start:start + count]

        tasks.append((start, rows, B))
        start += count

    result = [None] * len(A)

    # Create worker processes
    with multiprocessing.Pool(num_workers) as pool:

        # Send tasks to workers
        partial_results = pool.map(worker, tasks)

    # Combine partial results
    for start_row, partial in partial_results:
        result[start_row:start_row + len(partial)] = partial

    return result


if __name__ == "__main__":

    A = [
        [1, 2, 3, 4],
        [5, 6, 7, 8],
        [9, 10, 11, 12]
    ]

    B = [
        [1, 2, 3, 4],
        [5, 6, 7, 8],
        [9, 10, 11, 12],
        [13, 14, 15, 16]
    ]

    # SIZE = 1000

    # A = [
    #     [random.randint(1, 10) for _ in range(SIZE)]
    #     for _ in range(SIZE)
    # ]

    # B = [
    #     [random.randint(1, 10) for _ in range(SIZE)]
    #     for _ in range(SIZE)
    # ]

    print("Matrix A:")
    for row in A:
        print(row)

    print("\nMatrix B:")
    for row in B:
        print(row)

    # Sequential computation
    start = time.perf_counter()
    C1 = sequential_multiply(A, B)
    sequential_time = time.perf_counter() - start

    # Distributed computation
    start = time.perf_counter()
    C2 = distributed_multiply(A, B, 4)
    distributed_time = time.perf_counter() - start

    print("\nDistributed Result Matrix:")
    for row in C2:
        print(row)

    print("\nSequential Result:", C1 == C2)

    print(f"\nSequential Time: {sequential_time:.6f} seconds")
    print(f"Distributed Time: {distributed_time:.6f} seconds")
