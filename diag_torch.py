import sys, traceback, platform
print('sys.executable ->', sys.executable)
print('sys.version ->', sys.version)
print('platform ->', platform.platform())
print('\nsite-packages entries in sys.path:')
for p in sys.path:
    if 'site-packages' in p:
        print('  ', p)
print('\nAttempting to import torch...')
try:
    import torch
    print('torch imported:', getattr(torch, '__file__', 'unknown'))
    print('torch.version ->', getattr(torch, '__version__', 'unknown'))
except Exception as e:
    print('torch import failed:')
    traceback.print_exc()
