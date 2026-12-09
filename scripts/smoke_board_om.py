#!/usr/bin/env python3
"""Load and execute a fixed-shape OM once with synthetic inputs."""

import argparse
import json
import time

import acl
import numpy as np


DTYPES = {
    0: np.float32,
    1: np.float16,
    2: np.int8,
    3: np.int32,
    4: np.uint8,
    6: np.int16,
    7: np.uint16,
    8: np.uint32,
    9: np.int64,
    10: np.uint64,
    12: np.bool_,
}


def check(code, operation):
    if code:
        raise RuntimeError(f"{operation}: ACL error {code}: {acl.get_recent_err_msg()}")


def tensor_info(desc, is_input):
    api = acl.mdl
    count = (api.get_num_inputs if is_input else api.get_num_outputs)(desc)
    get_dims = api.get_input_dims if is_input else api.get_output_dims
    get_name = api.get_input_name_by_index if is_input else api.get_output_name_by_index
    get_type = api.get_input_data_type if is_input else api.get_output_data_type
    get_size = api.get_input_size_by_index if is_input else api.get_output_size_by_index
    result = []
    for index in range(count):
        dims, code = get_dims(desc, index)
        check(code, "get_dims")
        name = get_name(desc, index)
        dtype = get_type(desc, index)
        if dtype not in DTYPES:
            raise ValueError(f"Unsupported ACL dtype {dtype} for {name}")
        result.append({"name": name, "shape": dims["dims"], "dtype": dtype,
                       "bytes": get_size(desc, index)})
    return result


def sample(row, inputs):
    name = row["name"].split(":", 1)[0].lower()
    shape = row["shape"]
    if any(dim <= 0 for dim in shape):
        raise ValueError(f"Dynamic OM input is unsupported: {row}")
    value = np.zeros(shape, dtype=DTYPES[row["dtype"]])
    if name in ("attention_mask", "frame_mask"):
        value.fill(1)
    elif name.endswith("_lengths") or name == "lengths":
        token_lengths = [other["shape"][1] for other in inputs
                         if len(other["shape"]) == 2
                         and other["dtype"] in (3, 9)
                         and other["name"].split(":", 1)[0].lower() != name]
        value.fill(token_lengths[0] if token_lengths else 256)
    elif name == "abs_pos":
        value[:] = np.arange(shape[-1], dtype=value.dtype).reshape(shape)
    if value.nbytes != row["bytes"]:
        raise ValueError(f"ACL input size mismatch: {row}, numpy={value.nbytes}")
    return value


def run(path):
    initialized = False
    context = model_id = desc = None
    datasets, buffers, allocations = [], [], []
    try:
        check(acl.init(), "init")
        initialized = True
        check(acl.rt.set_device(0), "set_device")
        context, code = acl.rt.create_context(0)
        check(code, "create_context")
        start = time.perf_counter()
        model_id, code = acl.mdl.load_from_file(path)
        check(code, "load_from_file")
        load_ms = (time.perf_counter() - start) * 1000
        desc = acl.mdl.create_desc()
        check(acl.mdl.get_desc(desc, model_id), "get_desc")
        inputs = tensor_info(desc, True)
        outputs = tensor_info(desc, False)

        def make_dataset(rows):
            dataset = acl.mdl.create_dataset()
            datasets.append(dataset)
            pointers = []
            for row in rows:
                pointer, code = acl.rt.malloc(row["bytes"], 0)
                check(code, "malloc")
                allocations.append(pointer)
                buffer = acl.create_data_buffer(pointer, row["bytes"])
                buffers.append(buffer)
                _, code = acl.mdl.add_dataset_buffer(dataset, buffer)
                check(code, "add_dataset_buffer")
                pointers.append(pointer)
            return dataset, pointers

        input_set, input_ptrs = make_dataset(inputs)
        output_set, output_ptrs = make_dataset(outputs)
        for row, pointer in zip(inputs, input_ptrs):
            content = sample(row, inputs).tobytes()
            check(acl.rt.memcpy(pointer, row["bytes"], acl.util.bytes_to_ptr(content),
                                len(content), 1), "host_to_device")
        start = time.perf_counter()
        check(acl.mdl.execute(model_id, input_set, output_set), "execute")
        execute_ms = (time.perf_counter() - start) * 1000
        summaries = []
        for row, pointer in zip(outputs, output_ptrs):
            host, code = acl.rt.malloc_host(row["bytes"])
            check(code, "malloc_host")
            try:
                check(acl.rt.memcpy(host, row["bytes"], pointer, row["bytes"], 2),
                      "device_to_host")
                values = np.frombuffer(acl.util.ptr_to_bytes(host, row["bytes"]),
                                       dtype=DTYPES[row["dtype"]])
                summaries.append({**row, "finite": bool(np.isfinite(values).all()),
                                  "min": float(values.min()), "max": float(values.max())})
            finally:
                acl.rt.free_host(host)
        return {"status": "passed" if all(o["finite"] for o in summaries) else "nonfinite",
                "model": path, "load_ms": round(load_ms, 2),
                "execute_ms": round(execute_ms, 2), "inputs": inputs, "outputs": summaries}
    finally:
        for buffer in buffers:
            acl.destroy_data_buffer(buffer)
        for dataset in datasets:
            acl.mdl.destroy_dataset(dataset)
        for pointer in allocations:
            acl.rt.free(pointer)
        if desc is not None:
            acl.mdl.destroy_desc(desc)
        if model_id is not None:
            acl.mdl.unload(model_id)
        if context is not None:
            acl.rt.destroy_context(context)
        if initialized:
            acl.finalize()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("om")
    args = parser.parse_args()
    print(json.dumps(run(args.om), ensure_ascii=False))
