"""Lossless per-connection image references, with bounded deterministic LRU state."""
from collections import OrderedDict
import hashlib
import zlib
FIELDS={'camera','map_image','accumulated_map_image','image'}

REQUEST_LIMIT = 5_000_000
COMPRESSION = 'zlib-v1'
FRAME_PREFIX = b'RBZ1 '


def compress_request(data):
    compressed = zlib.compress(data, level=1)
    header = FRAME_PREFIX + str(len(compressed)).encode('ascii') + b'\n'
    return header + compressed if len(compressed) + len(header) < len(data)*.9 else data


def compressed_length(header):
    size = header[len(FRAME_PREFIX):-1]
    if not (1 <= len(size) <= 7 and size.isdigit() and 0 < int(size) <= REQUEST_LIMIT):
        raise ValueError('Invalid compressed model request size')
    return int(size)


def decompress_request(data):
    decoder = zlib.decompressobj()
    decoded = decoder.decompress(data, REQUEST_LIMIT + 1)
    if len(decoded) > REQUEST_LIMIT or not decoder.eof or decoder.unused_data:
        raise ValueError('Invalid compressed model request')
    return decoded

class WireImages:
    def __init__(self,capacity=8):
        self.images=OrderedDict();self.capacity=capacity
        self.compression = False
    def remember(self,key,value):
        self.images.pop(key,None);self.images[key]=value
        while len(self.images)>self.capacity:self.images.popitem(last=False)
    def encode(self,payload,enabled):
        supplied={}
        def visit(v,key=None):
            if key in FIELDS and isinstance(v,str):
                digest=hashlib.sha256(v.encode()).hexdigest()
                if digest not in self.images:supplied[digest]=v
                self.remember(digest,v)
                return {'_wire_image':digest} if enabled else v
            if isinstance(v,dict):return {k:visit(x,k) for k,x in v.items()}
            if isinstance(v,list):return [visit(x) for x in v]
            return v
        result=visit(payload)
        if enabled:result['_wire_images']=supplied
        return result
    def decode(self,payload):
        supplied=payload.get('_wire_images',{})
        if not isinstance(supplied,dict):raise ValueError('Invalid wire image dictionary')
        def visit(v,key=None):
            if key in FIELDS and isinstance(v,dict) and set(v)=={'_wire_image'}:
                digest=v['_wire_image'];raw=supplied.get(digest,self.images.get(digest))
                if not isinstance(raw,str) or hashlib.sha256(raw.encode()).hexdigest()!=digest:
                    raise ValueError('Missing or corrupt wire image reference')
                self.remember(digest,raw);return raw
            if key in FIELDS and isinstance(v,str):
                self.remember(hashlib.sha256(v.encode()).hexdigest(),v);return v
            if isinstance(v,dict):return {k:visit(x,k) for k,x in v.items() if k!='_wire_images'}
            if isinstance(v,list):return [visit(x) for x in v]
            return v
        return visit(payload)
