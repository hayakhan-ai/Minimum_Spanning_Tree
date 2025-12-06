import time, platform
def now_str():
    return time.strftime('%Y-%m-%d %H:%M:%S')
def sys_desc():
    return {
        'platform': platform.platform(),
        'python_version': platform.python_version()
    }
