from time import time

import numpy as np
from scipy.sparse import csr_matrix, hstack as sparse_hstack
import logging

from ..helper import get_var_edges


logger = logging.getLogger(__name__)


def objfun_jacobian_wrapper_sparse(free_vars, args, jacs, unravel_func, sd) -> np.ndarray:
    assert "mask_free_input" in args["ravel_args"] and not isinstance(args["ravel_args"]["mask_free_input"], bool), (
        "Analytical gradient only works for a ravel method that provides a mask to be applied on vars_full")
    mask_free_input = args["ravel_args"]["mask_free_input"]
    unraveled_vars = unravel_func(free_vars, args)
    landmarks, positions, oris_flu, cam_rotvecs, cam_ts, marker_var, lm_weights, mask_weights = unraveled_vars[:8]
    assert isinstance(mask_weights, np.ndarray), f"mask_weights must be a numpy array, but got {type(mask_weights)}"
    extra_args = unraveled_vars[8:]

    current_time = time()
    jac_time = 0

    sm, sk, sn = marker_var.shape[:3]

    rm = np.arange(sm) # Cameras
    rk = np.arange(sk) # Frames
    rn = np.arange(sn) # Landmarks
    rd = np.arange(sd) # Output dim
    rm_b = rm[:, None, None, None]
    rk_b = rk[None, :, None, None]
    rn_b = rn[None, None, :, None]
    rd_b = rd[None, None, None, :]

    result_size = (sm * sk * sn * sd)

    edges = get_var_edges(sm, sk, sn)
    jacs_sparse = []
    precision = args.get("precision", None)
    if precision is not None:
        dtype = np.float32 if precision == "float32" else np.float64
        landmarks = landmarks.astype(dtype, copy=False)
        positions = positions.astype(dtype, copy=False)
        oris_flu = oris_flu.astype(dtype, copy=False)
        cam_rotvecs = cam_rotvecs.astype(dtype, copy=False)
        cam_ts = cam_ts.astype(dtype, copy=False)
        marker_var = marker_var.astype(dtype, copy=False)
        lm_weights = lm_weights.astype(dtype, copy=False)
        mask_weights = mask_weights.astype(dtype, copy=False)
    else:
        dtype = None
    import jax.numpy as jnp
    landmarks = jnp.array(landmarks, copy=False)
    positions = jnp.array(positions, copy=False)
    oris_flu = jnp.array(oris_flu, copy=False)
    cam_ts = jnp.array(cam_ts, copy=False)
    cam_rotvecs = jnp.array(cam_rotvecs, copy=False)
    marker_var = jnp.array(marker_var, copy=False)
    mask_weights = jnp.array(mask_weights, copy=False)
    lm_weights = jnp.array(lm_weights, copy=False)

    import jax
    # Landmarks
    jac_idx = 0
    mask = mask_free_input[edges[jac_idx]:edges[jac_idx + 1]]

    n_cols = np.count_nonzero(mask)
    if n_cols == 0:
        jacs_sparse.append(csr_matrix(([], ([], [])), shape=(result_size, 0)))
    else:
        element_length = 3
        next_col = 0
        rows = np.empty((sm * sk * sd * n_cols,), dtype=int)
        cols = np.empty((sm * sk * sd * n_cols,), dtype=int)
        data = np.empty((sm * sk * sd * n_cols,), dtype=dtype)
        data_ptr = 0

        row_indices_base = (rm_b * (sk * sn * sd) +
                            rk_b * (sn * sd) +
                            rd_b).reshape(-1)


        jac_time_start = time()
        if sn > 1:
            j_all = (
                jax.vmap(
                    jacs[jac_idx],
                    in_axes=(0,None,None,None,2,2,2,*([None] * len(extra_args))),
                )(
                    landmarks[:, None],
                    positions,
                    oris_flu,
                    cam_rotvecs,
                    cam_ts,
                    marker_var[:, :, :, None],
                    lm_weights[:, :, :, None],
                    mask_weights[:, :, :, None],
                    *extra_args,
                )
            )
        else:
            j_all = [
                jacs[jac_idx](
                    landmarks[(i_n,)],
                    positions,
                    oris_flu,
                    cam_rotvecs,
                    cam_ts,
                    marker_var[:, :, (i_n,)],
                    lm_weights[:, :, (i_n,)],
                    mask_weights[:, :, (i_n,)],
                    *extra_args,
            ) for i_n in range(sn)]
        jac_time += time() - jac_time_start

        j_all = np.array(j_all)
        for i_n in range(sn):
            start_idx = i_n * element_length
            element_mask = mask[start_idx:(start_idx + element_length)]
            j = j_all[i_n][..., element_mask]

            en_cols = np.count_nonzero(element_mask)
            row_indices = row_indices_base + i_n * sd
            column_indices = np.tile(np.arange(next_col, next_col + en_cols), row_indices.size)
            row_indices = np.repeat(row_indices, en_cols)

            data_size = column_indices.size
            rows[data_ptr:data_ptr + data_size] = row_indices
            cols[data_ptr:data_ptr + data_size] = column_indices
            data[data_ptr:data_ptr + data_size] = j.ravel()
            data_ptr += data_size

            next_col += en_cols
        valid_mask = np.nonzero(~np.isnan(data))[0]  # Remove nans from undefined landmarks
        data = data[valid_mask]
        rows = rows[valid_mask]
        cols = cols[valid_mask]
        jacs_sparse.append(csr_matrix((data, (rows, cols)), shape=(result_size, n_cols)))

    # Positions, orientations
    for jac_idx in range(1, 3):
        mask = mask_free_input[edges[jac_idx]:edges[jac_idx + 1]]
        n_cols = np.count_nonzero(mask)
        if n_cols == 0:
            jacs_sparse.append(csr_matrix(([], ([], [])), shape=(result_size, 0)))
        else:
            element_length = 3
            next_col = 0
            data_ptr = 0

            row_indices_base = (rm_b * (sk * sn * sd) +
                                rn_b * sd +
                                rd_b).reshape(-1)

            jac_time_start = time()
            if sk > 1:
                j_all = jax.vmap(
                    jacs[jac_idx],
                    in_axes=(None,0,0,None,None,1,None,1,*([None] * len(extra_args)),
                    ),
                )(
                    landmarks,
                    positions[:, None],
                    oris_flu[:, None],
                    cam_rotvecs,
                    cam_ts,
                    marker_var[:, :, None],
                    lm_weights[:, None] if lm_weights.shape[0] > 1 else lm_weights,
                    mask_weights[:, :, None],
                    *extra_args,
                )[:, :,  :, :, 0, 0, :]
            else:
                j_all = [
                    jacs[jac_idx](
                        landmarks,
                        positions[(i_k,),],
                        oris_flu[(i_k,),],
                        cam_rotvecs,
                        cam_ts,
                        marker_var[:, (i_k,),],
                        lm_weights[(i_k,),] if lm_weights.shape[0] > 1 else lm_weights,
                        mask_weights[:, (i_k,),],
                        *extra_args,
                    ) for i_k in range(sk)]
            jac_time += time() - jac_time_start

            element_mask = mask.reshape(sk, element_length)
            en_cols_all = np.count_nonzero(element_mask, axis=1)
            col_starts = np.cumsum(en_cols_all) - en_cols_all

            rows = np.repeat(((rk * (sn * sd))[:, None] + row_indices_base[None, :]).ravel(), np.repeat(en_cols_all, row_indices_base.size))
            col_indices = col_starts[:, None] + np.cumsum(element_mask, axis=1) - 1

            j_all = np.asarray(j_all)

            broadcast_mask = np.broadcast_to(
                element_mask.reshape(sk, *([1] * (j_all.ndim - 2)), element_length),
                j_all.shape,
            )

            col_indices = np.broadcast_to(col_indices.reshape(
                    sk, *([1] * (j_all.ndim - 2)), element_length
                ),
                j_all.shape,
            )

            cols = col_indices[broadcast_mask].ravel()
            data = j_all[broadcast_mask].reshape(-1)
            valid_mask = np.nonzero(~np.isnan(data))[0]  # Remove nans from undefined landmarks
            data = data[valid_mask]
            rows = rows[valid_mask]
            cols = cols[valid_mask]

            jacs_sparse.append(csr_matrix((data, (rows, cols)), shape=(result_size, n_cols)))

    # cam_rotvecs, cam_ts and potential others, expected to be dense but small matrices
    for jac_idx in range(3, len(jacs)):
        mask = mask_free_input[edges[jac_idx]:edges[jac_idx + 1]]
        if np.count_nonzero(mask) == 0:
            jacs_sparse.append(csr_matrix(([], ([], [])), shape=(result_size, 0)))
            continue
        jac_time_start = time()
        j = np.array(jacs[jac_idx](landmarks, positions, oris_flu, cam_rotvecs, cam_ts,
                                   marker_var, lm_weights, mask_weights, *extra_args).reshape(result_size, -1))
        jac_time += time() - jac_time_start
        j[np.isnan(j)] = 0  # Remove nans from undefined landmarks
        jacs_sparse.append(csr_matrix(j[:, mask]))

    jac_sparse = sparse_hstack(jacs_sparse)
    jac_sparse.data = np.clip(jac_sparse.data, -1e9, 1e9)
    if logger.isEnabledFor(logging.DEBUG):
        logger.log(logging.DEBUG, f"Creating sparse Jacobian took {time() - current_time:.2f} seconds, of which {jac_time:.2f} seconds were spent calculating Jacobians and {time() - current_time - jac_time:.2f} seconds were spent on other operations.")
    return jac_sparse


def objfun_jacobian_wrapper_dense(free_vars, args, jacs, unravel_func, sd):
    assert "mask_free_input" in args["ravel_args"] and not isinstance(args["ravel_args"]["mask_free_input"], bool), (
        "Analytical gradient only works for a ravel method that provides a mask to be applied on vars_full")
    mask_free_input = args["ravel_args"]["mask_free_input"]

    obfun_inputs = unravel_func(free_vars, args)
    result_shape = obfun_inputs[5].shape[:-1] + (sd,)

    # TODO (minor speed) Do not calculate Jacobian if there are no related free variables
    obj_fcn_jacobian = [
        np.array(
            # Ravel over input dimensions
            j(*obfun_inputs).reshape(
                result_shape + (-1,))
        )
        for j in jacs
    ]

    # Concatenate along input dimensions
    obj_fcn_jacobian = np.concatenate(
        obj_fcn_jacobian,
        axis=4)
    # Ravel variable dimension
    obj_fcn_jacobian = obj_fcn_jacobian.reshape((np.prod(result_shape), mask_free_input.size))
    # Dump non-free variables
    obj_fcn_jacobian = obj_fcn_jacobian[:, mask_free_input]
    # There are nans here, but not in the repro wrapper. Why? Possibly arccos numerically > 1?
    obj_fcn_jacobian[np.isnan(obj_fcn_jacobian)] = 0
    return obj_fcn_jacobian


def make_jacobian_sparsity_mask(m, k, n, d, mask_free_input):
    # TODO: Make sparse matrix
    jac_sparsity_lm = np.zeros((m, k, n, d) + (n, 3), dtype=bool)
    for i_n in range(n):
        jac_sparsity_lm[:, :, i_n, :, i_n] = True
    jac_sparsity_lm = jac_sparsity_lm.reshape((m * k * n * d, -1))
    jac_sparsity_pos_rot = np.zeros((m, k, n, d) + (k, 3), dtype=bool)
    for i_k in range(k):
        jac_sparsity_pos_rot[:, i_k, :, :, i_k] = True
    jac_sparsity_pos_rot = jac_sparsity_pos_rot.reshape((m * k * n * d, -1))
    jac_sparsity_cam_pos_rot = np.ones((m, k, n, d) + (m, 3), dtype=bool)
    jac_sparsity_cam_pos_rot = jac_sparsity_cam_pos_rot.reshape((m * k * n * d, -1))
    jac_sparsity = np.hstack((jac_sparsity_lm,
                              jac_sparsity_pos_rot,
                              jac_sparsity_pos_rot,
                              jac_sparsity_cam_pos_rot,
                              jac_sparsity_cam_pos_rot,
                              ))
    # jac_sparsity[:] = True  # Until this gives the same result ...
    return jac_sparsity[:, mask_free_input]
