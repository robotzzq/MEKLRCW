import torch
import torch.nn.functional as nnf


def compute_affine_matrix_2d(
    batch_size,
    device,
    thetas=None,
    scales=None,
    shears=None,
    translates=None,
):
    # Rotation.
    rot_mat = torch.eye(3, requires_grad=True, device=device).repeat(batch_size, 1, 1)
    if thetas is not None:
        rot_mat[:, :2, :2] = torch.concat(
            [
                torch.stack([torch.cos(thetas), -torch.sin(thetas)], dim=2),
                torch.stack([torch.sin(thetas), torch.cos(thetas)], dim=2),
            ],
            dim=1,
        )

    # Scaling.
    scale_mat = torch.eye(3, requires_grad=True, device=device).repeat(batch_size, 1, 1)
    if scales is not None:
        scales_x, scales_y = scales.chunk(chunks=2, dim=1)
        scale_mat[:, :2, :2] = torch.concat(
            [
                torch.stack(
                    [scales_x, torch.zeros((batch_size, 1), device=device)], dim=2
                ),
                torch.stack(
                    [torch.zeros((batch_size, 1), device=device), scales_y], dim=2
                ),
            ],
            dim=1,
        )

    # Shearing.
    shear_mat = torch.eye(3, requires_grad=True, device=device).repeat(batch_size, 1, 1)
    if shears is not None:
        shears_x, shears_y = shears.chunk(chunks=2, dim=1)
        shear_mat[:, :2, :2] = torch.concat(
            [
                torch.stack(
                    [torch.ones((batch_size, 1), device=device), torch.tan(shears_x)],
                    dim=2,
                ),
                torch.stack(
                    [torch.tan(shears_y), torch.ones((batch_size, 1), device=device)],
                    dim=2,
                ),
            ],
            dim=1,
        )

    # affine_mat = torch.bmm(shear_mat, torch.bmm(scale_mat, rot_mat))
    # Translation.
    trans_mat = torch.eye(3, requires_grad=True, device=device).repeat(batch_size, 1, 1)
    if translates is not None:
        trans_mat[:, 0, 2] = translates[:, 0]
        trans_mat[:, 1, 2] = translates[:, 1]
        # affine_mat[:, :2, -1] = translates

    # inv_mat = torch.inverse(mat)
    return rot_mat, scale_mat, shear_mat, trans_mat


def compute_affine_matrix_3d(
    batch_size,
    device,
    thetas=None,
    scales=None,
    shears=None,
    translates=None,
):
    # B = thetas.shape[0]
    # device = thetas.device

    # Rotation.
    rot_mat = torch.eye(4, requires_grad=True, device=device).repeat(batch_size, 1, 1)
    if thetas is not None:
        thetas_x, thetas_y, thetas_z = thetas.chunk(chunks=3, dim=1)
        rot_mat_x = torch.concat(
            [
                torch.stack(
                    [
                        torch.ones((batch_size, 1), device=device),
                        torch.zeros((batch_size, 1), device=device),
                        torch.zeros((batch_size, 1), device=device),
                    ],
                    dim=2,
                ),
                torch.stack(
                    [
                        torch.zeros((batch_size, 1), device=device),
                        torch.cos(thetas_x),
                        -torch.sin(thetas_x),
                    ],
                    dim=2,
                ),
                torch.stack(
                    [
                        torch.zeros((batch_size, 1), device=device),
                        torch.sin(thetas_x),
                        torch.cos(thetas_x),
                    ],
                    dim=2,
                ),
            ],
            dim=1,
        )
        rot_mat_y = torch.concat(
            [
                torch.stack(
                    [
                        torch.cos(thetas_y),
                        torch.zeros((batch_size, 1), device=device),
                        torch.sin(thetas_y),
                    ],
                    dim=2,
                ),
                torch.stack(
                    [
                        torch.zeros((batch_size, 1), device=device),
                        torch.ones((batch_size, 1), device=device),
                        torch.zeros((batch_size, 1), device=device),
                    ],
                    dim=2,
                ),
                torch.stack(
                    [
                        -torch.sin(thetas_y),
                        torch.zeros((batch_size, 1), device=device),
                        torch.cos(thetas_y),
                    ],
                    dim=2,
                ),
            ],
            dim=1,
        )
        rot_mat_z = torch.concat(
            [
                torch.stack(
                    [
                        torch.cos(thetas_z),
                        -torch.sin(thetas_z),
                        torch.zeros((batch_size, 1), device=device),
                    ],
                    dim=2,
                ),
                torch.stack(
                    [
                        torch.sin(thetas_z),
                        torch.cos(thetas_z),
                        torch.zeros((batch_size, 1), device=device),
                    ],
                    dim=2,
                ),
                torch.stack(
                    [
                        torch.zeros((batch_size, 1), device=device),
                        torch.zeros((batch_size, 1), device=device),
                        torch.ones((batch_size, 1), device=device),
                    ],
                    dim=2,
                ),
            ],
            dim=1,
        )
        rot_mat[:, :3, :3] = torch.bmm(rot_mat_z, torch.bmm(rot_mat_y, rot_mat_x))
    # Scaling.
    scale_mat = torch.eye(4, requires_grad=True, device=device).repeat(batch_size, 1, 1)
    if scales is not None:
        scales_x, scales_y, scales_z = scales.chunk(chunks=3, dim=1)
        # scale_mat[:, 0, 0] = scales_x
        # scale_mat[:, 1, 1] = scales_y
        # scale_mat[:, 2, 2] = scales_z
        scale_mat[:, :3, :3] = torch.concat(
            [
                torch.stack(
                    [
                        scales_x,
                        torch.zeros((batch_size, 1), device=device),
                        torch.zeros((batch_size, 1), device=device),
                    ],
                    dim=2,
                ),
                torch.stack(
                    [
                        torch.zeros((batch_size, 1), device=device),
                        scales_y,
                        torch.zeros((batch_size, 1), device=device),
                    ],
                    dim=2,
                ),
                torch.stack(
                    [
                        torch.zeros((batch_size, 1), device=device),
                        torch.zeros((batch_size, 1), device=device),
                        scales_z,
                    ],
                    dim=2,
                ),
            ],
            dim=1,
        )

    # Shearing.
    shear_mat = torch.eye(4, requires_grad=True, device=device).repeat(batch_size, 1, 1)
    if shears is not None:
        (
            shears_xy,
            shears_yx,
            shears_xz,
            shears_zx,
            shears_yz,
            shears_zy,
        ) = shears.chunk(chunks=6, dim=1)
        # shear_mat[:, 0, 1] = torch.tan(shears_xy)
        # shear_mat[:, 0, 2] = torch.tan(shears_xz)
        # shear_mat[:, 1, 0] = torch.tan(shears_yx)
        # shear_mat[:, 1, 2] = torch.tan(shears_yz)
        # shear_mat[:, 2, 0] = torch.tan(shears_zx)
        # shear_mat[:, 2, 1] = torch.tan(shears_zy)
        shear_mat[:, :3, :3] = torch.concat(
            [
                torch.stack(
                    [
                        torch.ones((batch_size, 1), device=device),
                        torch.tan(shears_xy),
                        torch.tan(shears_xz),
                    ],
                    dim=2,
                ),
                torch.stack(
                    [
                        torch.tan(shears_yx),
                        torch.ones((batch_size, 1), device=device),
                        torch.tan(shears_yz),
                    ],
                    dim=2,
                ),
                torch.stack(
                    [
                        torch.tan(shears_zx),
                        torch.tan(shears_zy),
                        torch.ones((batch_size, 1), device=device),
                    ],
                    dim=2,
                ),
            ],
            dim=1,
        )

    # affine_mat = torch.bmm(shear_mat, torch.bmm(scale_mat, rot_mat))

    # Translation.
    # if translates is not None:
    #     affine_mat[:, :3, -1] = translates
    trans_mat = torch.eye(4, requires_grad=True, device=device).repeat(batch_size, 1, 1)
    if translates is not None:
        trans_mat[:, 0, 3] = translates[:, 0]
        trans_mat[:, 1, 3] = translates[:, 1]
        trans_mat[:, 2, 3] = translates[:, 2]
        # affine_mat[:, :2, -1] = translates

    return rot_mat, scale_mat, shear_mat, trans_mat


def affine_points(points, affine_mat):
    B, N, _ = points.shape
    points = torch.cat((points, torch.ones((B, N, 1), device=points.device)), dim=-1)
    warp_points = torch.bmm(affine_mat, points.permute(0, 2, 1))
    warp_points = warp_points.permute(0, 2, 1)
    return warp_points[:, :, :-1]


def random_affine_augment(
    images,
    segments=None,
    points=None,
    thetas=0.2,
    scales=0.2,
    shears=0.1,
    translates=0.2,
    scale_params=1.0,
    return_affine_matrix=False,
    padding_mode="zeros",
    align_corners=False,
):
    """Randomly augment moving image. Optionally augments corresponding
    segmentation and keypoints.

    :param images: Moving image to augment (bs, nch, l, w) or (bs, nch, l, w, h)
    :param thetas: max value of random rotation.
    :param translates: max value of random translation.
    :param scales: max value of random scaling.
    :param shears: max value of random shearing.
    :param scale_params: If set, scales parameters by this value. Use for ramping up
        degree of augmnetation.
    """
    B, device = images.shape[0], images.device
    if len(images.shape) == 4:
        dim = 2
    else:
        dim = 3
    # thetas = parse_rotate_param(thetas, dim)
    # translates = parse_translate_param(translates, dim)
    # scales = parse_scale_param(scales, dim)
    # shears = parse_shear_param(shears, dim)

    device = images.device

    # 2D images.
    if dim == 2:
        a = thetas[0] * scale_params
        ox = translates[0] * scale_params
        oy = translates[1] * scale_params
        sx = scales[0] * scale_params
        sy = scales[1] * scale_params
        zx = shears[0] * scale_params
        zy = shears[1] * scale_params
        thetas = torch.FloatTensor(B, 1).uniform_(-a, a).to(device)
        translates = torch.hstack(
            [
                torch.FloatTensor(B, 1).uniform_(-ox, ox),
                torch.FloatTensor(B, 1).uniform_(-oy, oy),
            ],
        ).to(device)
        scales = torch.hstack(
            [
                1 + torch.FloatTensor(B, 1).uniform_(-sx, sx),
                1 + torch.FloatTensor(B, 1).uniform_(sy, sy),
            ],
        ).to(device)
        shears = torch.hstack(
            [
                torch.FloatTensor(B, 1).uniform_(-zx, zx),
                torch.FloatTensor(B, 1).uniform_(-zy, zy),
            ],
        ).to(device)
        rot_mat, scale_mat, shear_mat, trans_mat = compute_affine_matrix_2d(
            B, device, thetas, scales, shears, translates
        )
    else:
        ax = thetas[0] * scale_params
        ay = thetas[1] * scale_params
        az = thetas[2] * scale_params
        ox = translates[0] * scale_params
        oy = translates[1] * scale_params
        oz = translates[2] * scale_params
        sx = scales[0] * scale_params
        sy = scales[1] * scale_params
        sz = scales[2] * scale_params
        zxy = shears[0] * scale_params
        zxz = shears[1] * scale_params
        zyx = shears[2] * scale_params
        zyz = shears[3] * scale_params
        zzx = shears[4] * scale_params
        zzy = shears[5] * scale_params
        thetas = torch.hstack(
            [
                torch.FloatTensor(B, 1).uniform_(-ax, ax),
                torch.FloatTensor(B, 1).uniform_(-ay, ay),
                torch.FloatTensor(B, 1).uniform_(-az, az),
            ],
        ).to(device)
        translates = torch.hstack(
            [
                torch.FloatTensor(B, 1).uniform_(-ox, ox),
                torch.FloatTensor(B, 1).uniform_(-oy, oy),
                torch.FloatTensor(B, 1).uniform_(-oz, oz),
            ],
        ).to(device)
        scales = torch.hstack(
            [
                1 + torch.FloatTensor(B, 1).uniform_(sx, sx),
                1 + torch.FloatTensor(B, 1).uniform_(sy, sy),
                1 + torch.FloatTensor(B, 1).uniform_(sz, sz),
            ],
        ).to(device)
        shears = torch.hstack(
            [
                torch.FloatTensor(B, 1).uniform_(-zxy, zxy),
                torch.FloatTensor(B, 1).uniform_(-zxz, zxz),
                torch.FloatTensor(B, 1).uniform_(-zyx, zyx),
                torch.FloatTensor(B, 1).uniform_(-zyz, zyz),
                torch.FloatTensor(B, 1).uniform_(-zzx, zzx),
                torch.FloatTensor(B, 1).uniform_(-zzy, zzy),
            ],
        ).to(device)
        rot_mat, scale_mat, shear_mat, trans_mat = compute_affine_matrix_3d(
            B, device, thetas, scales, shears, translates
        )

    affine_mat = torch.bmm(
        trans_mat, torch.bmm(shear_mat, torch.bmm(scale_mat, rot_mat))
    )
    # inv_affine_mat = torch.inverse(affine_mat)
    grid = nnf.affine_grid(
        torch.inverse(affine_mat)[:, :-1, :],
        images.shape,
        align_corners=align_corners,
    )
    images = nnf.grid_sample(
        images,
        grid,
        mode="bilinear",
        padding_mode=padding_mode,
        align_corners=align_corners,
    )
    res = (images,)
    if segments is not None:
        segments = nnf.grid_sample(
            segments,
            grid,
            mode="nearest",
            padding_mode=padding_mode,
            align_corners=align_corners,
        )
        res += (segments,)
    if points is not None:
        points = affine_points(points, affine_mat)
        res += (points,)
    if return_affine_matrix:
        res += (affine_mat,)

    return res[0] if len(res) == 1 else res
