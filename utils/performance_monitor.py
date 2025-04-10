import time
import logging
import os

# Find the project root directory relative to this file
# utils directory
current_dir = os.path.dirname(os.path.abspath(__file__))
# go up one level to project root incase it's not running from there
project_root = os.path.dirname(current_dir)

# Create logs directory in project root
log_dir = os.path.join(project_root, "logs")
os.makedirs(log_dir, exist_ok=True)

# Configure logging
log_file = os.path.join(log_dir, "performance.log")
logging.basicConfig(filename=log_file, level=logging.INFO, format="%(asctime)s - %(message)s")


def time_function(func):
    """Decorator to measure function execution time."""

    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        execution_time = end_time - start_time

        # Log execution time
        logging.info(f"{func.__name__} executed in {execution_time:.4f} seconds.")
        return result

    return wrapper


@time_function
def sample_task():
    """Example function to track performance."""
    time.sleep(1)
    print("Sample task completed!")


if __name__ == "__main__":
    sample_task()
    print(f"Performance monitoring enabled. Check {log_file}")