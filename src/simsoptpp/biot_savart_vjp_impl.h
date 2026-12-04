#include "simdhelpers.h"
#include "vec3dsimd.h"
#include <stdexcept>
#include "xtensor/core/xlayout.hpp"

// When compiled with C++17, then we use `if constexpr` to check for
// derivatives that need to be computed.  These are actually evaluated at
// compile time, e.g. the compiler creates two different functions, one that
// only computes the vjp for B, and one that computes the vjp for B and \nabla B.
//
#if __cplusplus >= 201703L
#define MYIF(c) if constexpr(c)
#else
#define MYIF(c) if(c)
#endif

#if defined(USE_XSIMD)

template<class T, int derivs>
void biot_savart_vjp_kernel(AlignedPaddedVec& pointsx, AlignedPaddedVec& pointsy, AlignedPaddedVec& pointsz,
            T& gamma, T& dgamma_by_dphi, T& v, T& res_gamma, T& res_dgamma_by_dphi, T& vgrad, T& res_grad_gamma,
            T& res_grad_dgamma_by_dphi) {
    if(gamma.layout() != xt::layout_type::row_major)
          throw std::runtime_error("gamma needs to be in row-major storage order");
    if(dgamma_by_dphi.layout() != xt::layout_type::row_major)
          throw std::runtime_error("dgamma_by_dphi needs to be in row-major storage order");
    if(res_gamma.layout() != xt::layout_type::row_major)
          throw std::runtime_error("res_gamma needs to be in row-major storage order");
    if(res_dgamma_by_dphi.layout() != xt::layout_type::row_major)
          throw std::runtime_error("res_dgamma_by_dphi needs to be in row-major storage order");
    if(res_grad_gamma.layout() != xt::layout_type::row_major)
          throw std::runtime_error("res_grad_gamma needs to be in row-major storage order");
    if(res_grad_dgamma_by_dphi.layout() != xt::layout_type::row_major)
          throw std::runtime_error("res_grad_dgamma_by_dphi needs to be in row-major storage order");
    int num_points         = pointsx.size();
    int num_quad_points    = gamma.shape(0);
    constexpr int simd_size = xsimd::simd_type<double>::size;
    double* gamma_j_ptr = &(gamma(0, 0));
    double* dgamma_j_by_dphi_ptr = &(dgamma_by_dphi(0, 0));
    double* res_dgamma_by_dphi_ptr = &(res_dgamma_by_dphi(0, 0));
    double* res_gamma_ptr = &(res_gamma(0, 0));
    double* res_grad_dgamma_by_dphi_ptr = &(res_grad_dgamma_by_dphi(0, 0));
    double* res_grad_gamma_ptr = &(res_grad_gamma(0, 0));
    for(int i = 0; i < num_points-num_points%simd_size; i += simd_size) {
        Vec3dSimd point_i = Vec3dSimd(&(pointsx[i]), &(pointsy[i]), &(pointsz[i]));
        auto v_i   = Vec3dSimd();
        auto vgrad_i = vector<Vec3dSimd, xs::aligned_allocator<Vec3dSimd, xs::default_arch::alignment()>>{
                Vec3dSimd(), Vec3dSimd(), Vec3dSimd()
            };
        // v/vgrad are interleaved (point, component[, component]) arrays and batches
        // have no per-lane write via operator[] anymore; gather the lanes into small
        // contiguous buffers first, then load each buffer into a batch in one shot.
        alignas(xs::default_arch::alignment()) double v_x[simd_size], v_y[simd_size], v_z[simd_size];
        alignas(xs::default_arch::alignment()) double vgrad_x[3][simd_size], vgrad_y[3][simd_size], vgrad_z[3][simd_size];
#pragma unroll
        for(int k=0; k<simd_size; k++){
            v_x[k] = v(i+k, 0);
            v_y[k] = v(i+k, 1);
            v_z[k] = v(i+k, 2);
            MYIF(derivs>0) {
#pragma unroll
                for (int dd = 0; dd < 3; ++dd) {
                    vgrad_x[dd][k] = vgrad(i+k, dd, 0);
                    vgrad_y[dd][k] = vgrad(i+k, dd, 1);
                    vgrad_z[dd][k] = vgrad(i+k, dd, 2);
                }
            }
        }
        v_i = Vec3dSimd(xs::load_aligned(v_x), xs::load_aligned(v_y), xs::load_aligned(v_z));
        MYIF(derivs>0) {
#pragma unroll
            for (int dd = 0; dd < 3; ++dd) {
                vgrad_i[dd] = Vec3dSimd(xs::load_aligned(vgrad_x[dd]), xs::load_aligned(vgrad_y[dd]), xs::load_aligned(vgrad_z[dd]));
            }
        }

        for (int j = 0; j < num_quad_points; ++j) {
            auto dgamma_j_by_dphi = Vec3d{ dgamma_j_by_dphi_ptr[3*j+0], dgamma_j_by_dphi_ptr[3*j+1], dgamma_j_by_dphi_ptr[3*j+2] };
            auto diff = point_i - Vec3dSimd(gamma_j_ptr[3*j+0], gamma_j_ptr[3*j+1], gamma_j_ptr[3*j+2]);
            auto norm_diff_2 = normsq(diff);
            auto norm_diff_inv = rsqrt(norm_diff_2);
            auto norm_diff_2_inv = norm_diff_inv*norm_diff_inv;
            auto norm_diff_3_inv = norm_diff_2_inv*norm_diff_inv;
            auto norm_diff_5_inv = norm_diff_3_inv*norm_diff_2_inv;
            auto norm_diff_5_inv_times_3 = 3.*norm_diff_5_inv;

            auto res_dgamma_by_dphi_add = cross(diff, v_i) * norm_diff_3_inv;
            res_dgamma_by_dphi_ptr[3*j+0] += xsimd::reduce_add(res_dgamma_by_dphi_add.x);
            res_dgamma_by_dphi_ptr[3*j+1] += xsimd::reduce_add(res_dgamma_by_dphi_add.y);
            res_dgamma_by_dphi_ptr[3*j+2] += xsimd::reduce_add(res_dgamma_by_dphi_add.z);

            auto cross_dgamma_j_by_dphi_diff = cross(dgamma_j_by_dphi, diff);
            auto res_gamma_add = cross(dgamma_j_by_dphi, v_i) * norm_diff_3_inv;
            res_gamma_add += diff * inner(cross_dgamma_j_by_dphi_diff, v_i) * (norm_diff_5_inv_times_3);
            res_gamma_ptr[3*j+0] += xsimd::reduce_add(res_gamma_add.x);
            res_gamma_ptr[3*j+1] += xsimd::reduce_add(res_gamma_add.y);
            res_gamma_ptr[3*j+2] += xsimd::reduce_add(res_gamma_add.z);

            MYIF(derivs>0) {
                auto norm_diff_7_inv = norm_diff_5_inv*norm_diff_2_inv;
                auto res_grad_dgamma_by_dphi_add = Vec3dSimd();
                auto res_grad_gamma_add = Vec3dSimd();

#pragma unroll
                for(int k=0; k<3; k++){
                    auto eksimd = Vec3dSimd();
                    eksimd[k] += 1.;
                    Vec3d ek = Vec3d::Zero();
                    ek[k] = 1.;
                    res_grad_dgamma_by_dphi_add += cross(k, vgrad_i[k]) * norm_diff_3_inv;
                    res_grad_dgamma_by_dphi_add -= cross(diff, vgrad_i[k]) * (diff[k] * norm_diff_5_inv_times_3);

                    res_grad_gamma_add += diff * (inner(cross(dgamma_j_by_dphi, ek), vgrad_i[k]) * norm_diff_5_inv_times_3);
                    res_grad_gamma_add += eksimd * (inner(cross_dgamma_j_by_dphi_diff, vgrad_i[k]) * norm_diff_5_inv_times_3);
                    res_grad_gamma_add += cross(vgrad_i[k], dgamma_j_by_dphi) * (norm_diff_5_inv_times_3 * diff[k]);
                    res_grad_gamma_add -= diff * (15. * diff[k] * inner(cross_dgamma_j_by_dphi_diff, vgrad_i[k]) * norm_diff_7_inv);
                }
                res_grad_dgamma_by_dphi_ptr[3*j+0] += xsimd::reduce_add(res_grad_dgamma_by_dphi_add.x);
                res_grad_dgamma_by_dphi_ptr[3*j+1] += xsimd::reduce_add(res_grad_dgamma_by_dphi_add.y);
                res_grad_dgamma_by_dphi_ptr[3*j+2] += xsimd::reduce_add(res_grad_dgamma_by_dphi_add.z);
                res_grad_gamma_ptr[3*j+0] += xsimd::reduce_add(res_grad_gamma_add.x);
                res_grad_gamma_ptr[3*j+1] += xsimd::reduce_add(res_grad_gamma_add.y);
                res_grad_gamma_ptr[3*j+2] += xsimd::reduce_add(res_grad_gamma_add.z);
            }
        }
    }
    for (int i = num_points - num_points % simd_size; i < num_points; ++i) {
        auto point_i = Vec3d{pointsx[i], pointsy[i], pointsz[i]};
        Vec3d v_i   = Vec3d::Zero();
        auto vgrad_i = vector<Vec3d>{
            Vec3d::Zero(), Vec3d::Zero(), Vec3d::Zero()
            };
#pragma unroll
        for (int d = 0; d < 3; ++d) {
            v_i[d] = v(i, d);
            MYIF(derivs>0) {
                for (int dd = 0; dd < 3; ++dd) {
                    vgrad_i[dd][d] = vgrad(i, dd, d);
                }
            }
        }
        for (int j = 0; j < num_quad_points; ++j) {
            Vec3d diff = point_i - Vec3d{gamma_j_ptr[3*j+0], gamma_j_ptr[3*j+1], gamma_j_ptr[3*j+2]};
            Vec3d dgamma_j_by_dphi = Vec3d{dgamma_j_by_dphi_ptr[3*j+0], dgamma_j_by_dphi_ptr[3*j+1], dgamma_j_by_dphi_ptr[3*j+2]};
            double norm_diff = norm(diff);
            double norm_diff_inv = 1/norm_diff;
            double norm_diff_2_inv = norm_diff_inv*norm_diff_inv;
            double norm_diff_3_inv = norm_diff_2_inv*norm_diff_inv;
            double norm_diff_5_inv = norm_diff_3_inv*norm_diff_2_inv;
            double norm_diff_5_inv_times_3 = 3.*norm_diff_5_inv;

            Vec3d res_dgamma_by_dphi_add = cross(diff, v_i) * norm_diff_3_inv;
            res_dgamma_by_dphi(j, 0) += res_dgamma_by_dphi_add.coeff(0);
            res_dgamma_by_dphi(j, 1) += res_dgamma_by_dphi_add.coeff(1);
            res_dgamma_by_dphi(j, 2) += res_dgamma_by_dphi_add.coeff(2);

            Vec3d cross_dgamma_j_by_dphi_diff = cross(dgamma_j_by_dphi, diff);
            Vec3d res_gamma_add = cross(dgamma_j_by_dphi, v_i) * norm_diff_3_inv;
            res_gamma_add += diff * inner(cross_dgamma_j_by_dphi_diff, v_i) * (norm_diff_5_inv_times_3);
            res_gamma(j, 0) += res_gamma_add.coeff(0);
            res_gamma(j, 1) += res_gamma_add.coeff(1);
            res_gamma(j, 2) += res_gamma_add.coeff(2);

            MYIF(derivs>0) {
                double norm_diff_7_inv = norm_diff_5_inv*norm_diff_2_inv;
                Vec3d res_grad_dgamma_by_dphi_add = Vec3d::Zero();
                Vec3d res_grad_gamma_add = Vec3d::Zero();

#pragma unroll
                for(int k=0; k<3; k++){
                    Vec3d ek = Vec3d::Zero();
                    ek[k] = 1.;
                    res_grad_dgamma_by_dphi_add += cross(k, vgrad_i[k]) * norm_diff_3_inv;
                    res_grad_dgamma_by_dphi_add -= cross(diff, vgrad_i[k]) * (diff[k] * norm_diff_5_inv_times_3);

                    res_grad_gamma_add += diff * (inner(cross(dgamma_j_by_dphi, k), vgrad_i[k]) * norm_diff_5_inv_times_3);
                    res_grad_gamma_add += ek * (inner(cross_dgamma_j_by_dphi_diff, vgrad_i[k]) * norm_diff_5_inv_times_3);
                    res_grad_gamma_add += cross(vgrad_i[k], dgamma_j_by_dphi) * (norm_diff_5_inv_times_3 * diff[k]);
                    res_grad_gamma_add -= diff * (15. * diff[k] * inner(cross_dgamma_j_by_dphi_diff, vgrad_i[k]) * norm_diff_7_inv);
                }
                res_grad_dgamma_by_dphi(j, 0) += res_grad_dgamma_by_dphi_add.coeff(0);
                res_grad_dgamma_by_dphi(j, 1) += res_grad_dgamma_by_dphi_add.coeff(1);
                res_grad_dgamma_by_dphi(j, 2) += res_grad_dgamma_by_dphi_add.coeff(2);
                res_grad_gamma(j, 0) += res_grad_gamma_add.coeff(0);
                res_grad_gamma(j, 1) += res_grad_gamma_add.coeff(1);
                res_grad_gamma(j, 2) += res_grad_gamma_add.coeff(2);
            }
        }
    }
}

#else

template<class T, int derivs>
void biot_savart_vjp_kernel(AlignedPaddedVec& pointsx, AlignedPaddedVec& pointsy, AlignedPaddedVec& pointsz,
            T& gamma, T& dgamma_by_dphi, T& v, T& res_gamma, T& res_dgamma_by_dphi, T& vgrad, T& res_grad_gamma,
            T& res_grad_dgamma_by_dphi) {
    if(gamma.layout() != xt::layout_type::row_major)
          throw std::runtime_error("gamma needs to be in row-major storage order");
    if(dgamma_by_dphi.layout() != xt::layout_type::row_major)
          throw std::runtime_error("dgamma_by_dphi needs to be in row-major storage order");
    if(res_gamma.layout() != xt::layout_type::row_major)
          throw std::runtime_error("res_gamma needs to be in row-major storage order");
    if(res_dgamma_by_dphi.layout() != xt::layout_type::row_major)
          throw std::runtime_error("res_dgamma_by_dphi needs to be in row-major storage order");
    if(res_grad_gamma.layout() != xt::layout_type::row_major)
          throw std::runtime_error("res_grad_gamma needs to be in row-major storage order");
    if(res_grad_dgamma_by_dphi.layout() != xt::layout_type::row_major)
          throw std::runtime_error("res_grad_dgamma_by_dphi needs to be in row-major storage order");
    int num_points         = pointsx.size();
    int num_quad_points    = gamma.shape(0);
    double* gamma_j_ptr = &(gamma(0, 0));
    double* dgamma_j_by_dphi_ptr = &(dgamma_by_dphi(0, 0));
    double* res_dgamma_by_dphi_ptr = &(res_dgamma_by_dphi(0, 0));
    double* res_gamma_ptr = &(res_gamma(0, 0));
    double* res_grad_dgamma_by_dphi_ptr = &(res_grad_dgamma_by_dphi(0, 0));
    double* res_grad_gamma_ptr = &(res_grad_gamma(0, 0));
    for(int i = 0; i < num_points; i++) {
        Vec3dStd point_i = Vec3dStd(&(pointsx[i]), &(pointsy[i]), &(pointsz[i]));
        auto v_i   = Vec3dStd();
        auto vgrad_i = vector<Vec3dStd>{
                Vec3dStd(), Vec3dStd(), Vec3dStd()
            };
#pragma unroll
            for (int d = 0; d < 3; ++d) {
                v_i[d] = v(i, d);
                MYIF(derivs>0) {
#pragma unroll
                    for (int dd = 0; dd < 3; ++dd) {
                        vgrad_i[dd][d] = vgrad(i, dd, d);
                    }
                }
            }

        for (int j = 0; j < num_quad_points; ++j) {
            auto dgamma_j_by_dphi = Vec3d{ dgamma_j_by_dphi_ptr[3*j+0], dgamma_j_by_dphi_ptr[3*j+1], dgamma_j_by_dphi_ptr[3*j+2] };
            auto diff = point_i - Vec3dStd(gamma_j_ptr[3*j+0], gamma_j_ptr[3*j+1], gamma_j_ptr[3*j+2]);
            auto norm_diff_2 = normsq(diff);
            auto norm_diff_inv = rsqrt(norm_diff_2);
            auto norm_diff_2_inv = norm_diff_inv*norm_diff_inv;
            auto norm_diff_3_inv = norm_diff_2_inv*norm_diff_inv;
            auto norm_diff_5_inv = norm_diff_3_inv*norm_diff_2_inv;
            auto norm_diff_5_inv_times_3 = 3.*norm_diff_5_inv;

            auto res_dgamma_by_dphi_add = cross(diff, v_i) * norm_diff_3_inv;
            res_dgamma_by_dphi_ptr[3*j+0] += res_dgamma_by_dphi_add.x;
            res_dgamma_by_dphi_ptr[3*j+1] += res_dgamma_by_dphi_add.y;
            res_dgamma_by_dphi_ptr[3*j+2] += res_dgamma_by_dphi_add.z;

            auto cross_dgamma_j_by_dphi_diff = cross(dgamma_j_by_dphi, diff);
            auto res_gamma_add = cross(dgamma_j_by_dphi, v_i) * norm_diff_3_inv;
            res_gamma_add += diff * inner(cross_dgamma_j_by_dphi_diff, v_i) * (norm_diff_5_inv_times_3);
            res_gamma_ptr[3*j+0] += res_gamma_add.x;
            res_gamma_ptr[3*j+1] += res_gamma_add.y;
            res_gamma_ptr[3*j+2] += res_gamma_add.z;

            MYIF(derivs>0) {
                auto norm_diff_7_inv = norm_diff_5_inv*norm_diff_2_inv;
                auto res_grad_dgamma_by_dphi_add = Vec3dStd();
                auto res_grad_gamma_add = Vec3dStd();

#pragma unroll
                for(int k=0; k<3; k++){
                    auto eksimd = Vec3dStd();
                    eksimd[k] += 1.;
                    Vec3d ek = Vec3d::Zero();
                    ek[k] = 1.;
                    res_grad_dgamma_by_dphi_add += cross(k, vgrad_i[k]) * norm_diff_3_inv;
                    res_grad_dgamma_by_dphi_add -= cross(diff, vgrad_i[k]) * (diff[k] * norm_diff_5_inv_times_3);

                    res_grad_gamma_add += diff * (inner(cross(dgamma_j_by_dphi, ek), vgrad_i[k]) * norm_diff_5_inv_times_3);
                    res_grad_gamma_add += eksimd * (inner(cross_dgamma_j_by_dphi_diff, vgrad_i[k]) * norm_diff_5_inv_times_3);
                    res_grad_gamma_add += cross(vgrad_i[k], dgamma_j_by_dphi) * (norm_diff_5_inv_times_3 * diff[k]);
                    res_grad_gamma_add -= diff * (15. * diff[k] * inner(cross_dgamma_j_by_dphi_diff, vgrad_i[k]) * norm_diff_7_inv);
                }
                res_grad_dgamma_by_dphi_ptr[3*j+0] += res_grad_dgamma_by_dphi_add.x;
                res_grad_dgamma_by_dphi_ptr[3*j+1] += res_grad_dgamma_by_dphi_add.y;
                res_grad_dgamma_by_dphi_ptr[3*j+2] += res_grad_dgamma_by_dphi_add.z;
                res_grad_gamma_ptr[3*j+0] += res_grad_gamma_add.x;
                res_grad_gamma_ptr[3*j+1] += res_grad_gamma_add.y;
                res_grad_gamma_ptr[3*j+2] += res_grad_gamma_add.z;
            }
        }
    }
}

#endif

#if defined(USE_XSIMD)

template<class T, int derivs>
void biot_savart_vector_potential_vjp_kernel(
            AlignedPaddedVec& pointsx, AlignedPaddedVec& pointsy, AlignedPaddedVec& pointsz,
            T& gamma, T& dgamma_by_dphi, T& v, T& res_gamma, T& res_dgamma_by_dphi, T& vgrad, T& res_grad_gamma, T& res_grad_dgamma_by_dphi) {

    if(gamma.layout() != xt::layout_type::row_major)
          throw std::runtime_error("gamma needs to be in row-major storage order");
    if(dgamma_by_dphi.layout() != xt::layout_type::row_major)
          throw std::runtime_error("dgamma_by_dphi needs to be in row-major storage order");
    if(res_gamma.layout() != xt::layout_type::row_major)
          throw std::runtime_error("res_gamma needs to be in row-major storage order");
    if(res_dgamma_by_dphi.layout() != xt::layout_type::row_major)
          throw std::runtime_error("res_dgamma_by_dphi needs to be in row-major storage order");
    if(res_grad_gamma.layout() != xt::layout_type::row_major)
          throw std::runtime_error("res_grad_gamma needs to be in row-major storage order");
    if(res_grad_dgamma_by_dphi.layout() != xt::layout_type::row_major)
          throw std::runtime_error("res_grad_dgamma_by_dphi needs to be in row-major storage order");
    int num_points         = pointsx.size();
    int num_quad_points    = gamma.shape(0);
    constexpr int simd_size = xsimd::simd_type<double>::size;
    double* gamma_j_ptr = &(gamma(0, 0));
    double* dgamma_j_by_dphi_ptr = &(dgamma_by_dphi(0, 0));
    double* res_dgamma_by_dphi_ptr = &(res_dgamma_by_dphi(0, 0));
    double* res_gamma_ptr = &(res_gamma(0, 0));
    double* res_grad_dgamma_by_dphi_ptr = &(res_grad_dgamma_by_dphi(0, 0));
    double* res_grad_gamma_ptr = &(res_grad_gamma(0, 0));
    for(int i = 0; i < num_points-num_points%simd_size; i += simd_size) {
        Vec3dSimd point_i = Vec3dSimd(&(pointsx[i]), &(pointsy[i]), &(pointsz[i]));
        auto v_i   = Vec3dSimd();
        auto vgrad_i = vector<Vec3dSimd, xs::aligned_allocator<Vec3dSimd, xs::default_arch::alignment()>>{
                Vec3dSimd(), Vec3dSimd(), Vec3dSimd()
            };
        // v/vgrad are interleaved (point, component[, component]) arrays and batches
        // have no per-lane write via operator[] anymore; gather the lanes into small
        // contiguous buffers first, then load each buffer into a batch in one shot.
        alignas(xs::default_arch::alignment()) double v_x[simd_size], v_y[simd_size], v_z[simd_size];
        alignas(xs::default_arch::alignment()) double vgrad_x[3][simd_size], vgrad_y[3][simd_size], vgrad_z[3][simd_size];
#pragma unroll
        for(int k=0; k<simd_size; k++){
            v_x[k] = v(i+k, 0);
            v_y[k] = v(i+k, 1);
            v_z[k] = v(i+k, 2);
            MYIF(derivs>0) {
#pragma unroll
                for (int dd = 0; dd < 3; ++dd) {
                    vgrad_x[dd][k] = vgrad(i+k, dd, 0);
                    vgrad_y[dd][k] = vgrad(i+k, dd, 1);
                    vgrad_z[dd][k] = vgrad(i+k, dd, 2);
                }
            }
        }
        v_i = Vec3dSimd(xs::load_aligned(v_x), xs::load_aligned(v_y), xs::load_aligned(v_z));
        MYIF(derivs>0) {
#pragma unroll
            for (int dd = 0; dd < 3; ++dd) {
                vgrad_i[dd] = Vec3dSimd(xs::load_aligned(vgrad_x[dd]), xs::load_aligned(vgrad_y[dd]), xs::load_aligned(vgrad_z[dd]));
            }
        }

        for (int j = 0; j < num_quad_points; ++j) {
            auto dgamma_j_by_dphi = Vec3d{ dgamma_j_by_dphi_ptr[3*j+0], dgamma_j_by_dphi_ptr[3*j+1], dgamma_j_by_dphi_ptr[3*j+2] };
            auto diff = point_i - Vec3dSimd(gamma_j_ptr[3*j+0], gamma_j_ptr[3*j+1], gamma_j_ptr[3*j+2]);
            auto norm_diff_2 = normsq(diff);
            auto norm_diff_inv = rsqrt(norm_diff_2);
            auto norm_diff_inv_3 = norm_diff_inv * norm_diff_inv * norm_diff_inv;

            auto res_dgamma_by_dphi_add = v_i * norm_diff_inv;
            res_dgamma_by_dphi_ptr[3*j+0] += xsimd::reduce_add(res_dgamma_by_dphi_add.x);
            res_dgamma_by_dphi_ptr[3*j+1] += xsimd::reduce_add(res_dgamma_by_dphi_add.y);
            res_dgamma_by_dphi_ptr[3*j+2] += xsimd::reduce_add(res_dgamma_by_dphi_add.z);

            auto vi_dot_dgamma_dphi_j = inner(v_i, dgamma_j_by_dphi); 
            auto res_gamma_add = diff * (vi_dot_dgamma_dphi_j * norm_diff_inv_3);
            res_gamma_ptr[3*j+0] += xsimd::reduce_add(res_gamma_add.x);
            res_gamma_ptr[3*j+1] += xsimd::reduce_add(res_gamma_add.y);
            res_gamma_ptr[3*j+2] += xsimd::reduce_add(res_gamma_add.z);

            MYIF(derivs>0) {
                auto norm_diff_inv_5 = norm_diff_inv_3 * norm_diff_inv * norm_diff_inv;
                auto res_grad_dgamma_by_dphi_add = Vec3dSimd();
                auto res_grad_gamma_add = Vec3dSimd();
#pragma unroll
                for(int k=0; k<3; k++){
                    res_grad_dgamma_by_dphi_add -= vgrad_i[k] * norm_diff_inv_3 * diff[k]  ;
                    res_grad_gamma_add -= diff * inner(vgrad_i[k], dgamma_j_by_dphi) * (3 * diff[k]) * norm_diff_inv_5;
                }

                res_grad_gamma_add.x += inner(vgrad_i[0], dgamma_j_by_dphi) * norm_diff_inv_3;
                res_grad_gamma_add.y += inner(vgrad_i[1], dgamma_j_by_dphi) * norm_diff_inv_3;
                res_grad_gamma_add.z += inner(vgrad_i[2], dgamma_j_by_dphi) * norm_diff_inv_3;
                res_grad_dgamma_by_dphi_ptr[3*j+0] += xsimd::reduce_add(res_grad_dgamma_by_dphi_add.x);
                res_grad_dgamma_by_dphi_ptr[3*j+1] += xsimd::reduce_add(res_grad_dgamma_by_dphi_add.y);
                res_grad_dgamma_by_dphi_ptr[3*j+2] += xsimd::reduce_add(res_grad_dgamma_by_dphi_add.z);
                res_grad_gamma_ptr[3*j+0] += xsimd::reduce_add(res_grad_gamma_add.x);
                res_grad_gamma_ptr[3*j+1] += xsimd::reduce_add(res_grad_gamma_add.y);
                res_grad_gamma_ptr[3*j+2] += xsimd::reduce_add(res_grad_gamma_add.z);
            }
        }
    }
    for (int i = num_points - num_points % simd_size; i < num_points; ++i) {
        auto point_i = Vec3d{pointsx[i], pointsy[i], pointsz[i]};
        
        Vec3d v_i   = Vec3d::Zero();
        auto vgrad_i = vector<Vec3d>{
            Vec3d::Zero(), Vec3d::Zero(), Vec3d::Zero()
            };
#pragma unroll
        for (int d = 0; d < 3; ++d) {
            v_i[d] = v(i, d);
            MYIF(derivs>0) {
                for (int dd = 0; dd < 3; ++dd) {
                    vgrad_i[dd][d] = vgrad(i, dd, d);
                }
            }
        }
        for (int j = 0; j < num_quad_points; ++j) {
            Vec3d diff = point_i - Vec3d{gamma_j_ptr[3*j+0], gamma_j_ptr[3*j+1], gamma_j_ptr[3*j+2]};
            Vec3d dgamma_j_by_dphi = Vec3d{dgamma_j_by_dphi_ptr[3*j+0], dgamma_j_by_dphi_ptr[3*j+1], dgamma_j_by_dphi_ptr[3*j+2]};
            auto norm_diff = norm(diff);
            auto norm_diff_inv = 1./norm_diff;
            auto norm_diff_inv_3 = norm_diff_inv * norm_diff_inv * norm_diff_inv;

            auto res_dgamma_by_dphi_add = v_i * norm_diff_inv;
            res_dgamma_by_dphi(j, 0) += res_dgamma_by_dphi_add.coeff(0);
            res_dgamma_by_dphi(j, 1) += res_dgamma_by_dphi_add.coeff(1);
            res_dgamma_by_dphi(j, 2) += res_dgamma_by_dphi_add.coeff(2);
            
            auto vi_dot_dgamma_dphi_j = inner(v_i, dgamma_j_by_dphi); 
            auto res_gamma_add = diff * (vi_dot_dgamma_dphi_j * norm_diff_inv_3);
            res_gamma(j, 0) += res_gamma_add.coeff(0);
            res_gamma(j, 1) += res_gamma_add.coeff(1);
            res_gamma(j, 2) += res_gamma_add.coeff(2);
             
            MYIF(derivs>0) {
                auto norm_diff_inv_5 = norm_diff_inv_3 * norm_diff_inv * norm_diff_inv;
                auto res_grad_dgamma_by_dphi_add = Vec3d{0.,0.,0.};
                auto res_grad_gamma_add = Vec3d{0.,0.,0.};
#pragma unroll
                for(int k=0; k<3; k++){
                    res_grad_dgamma_by_dphi_add -= vgrad_i[k] * norm_diff_inv_3 * diff[k]  ;
                    res_grad_gamma_add -= diff * inner(vgrad_i[k], dgamma_j_by_dphi) * (3 * diff[k]) * norm_diff_inv_5;
                }
                res_grad_gamma_add += Vec3d{inner(vgrad_i[0], dgamma_j_by_dphi), inner(vgrad_i[1], dgamma_j_by_dphi) , inner(vgrad_i[2], dgamma_j_by_dphi)}  * norm_diff_inv_3;

                res_grad_dgamma_by_dphi(j, 0) += res_grad_dgamma_by_dphi_add.coeff(0);
                res_grad_dgamma_by_dphi(j, 1) += res_grad_dgamma_by_dphi_add.coeff(1);
                res_grad_dgamma_by_dphi(j, 2) += res_grad_dgamma_by_dphi_add.coeff(2);
                res_grad_gamma(j, 0) += res_grad_gamma_add.coeff(0);
                res_grad_gamma(j, 1) += res_grad_gamma_add.coeff(1);
                res_grad_gamma(j, 2) += res_grad_gamma_add.coeff(2);
            }
        }
    }
}

#else

template<class T, int derivs>
void biot_savart_vector_potential_vjp_kernel(
            AlignedPaddedVec& pointsx, AlignedPaddedVec& pointsy, AlignedPaddedVec& pointsz,
            T& gamma, T& dgamma_by_dphi, T& v, T& res_gamma, T& res_dgamma_by_dphi, T& vgrad, T& res_grad_gamma, T& res_grad_dgamma_by_dphi) {

    if(gamma.layout() != xt::layout_type::row_major)
          throw std::runtime_error("gamma needs to be in row-major storage order");
    if(dgamma_by_dphi.layout() != xt::layout_type::row_major)
          throw std::runtime_error("dgamma_by_dphi needs to be in row-major storage order");
    if(res_gamma.layout() != xt::layout_type::row_major)
          throw std::runtime_error("res_gamma needs to be in row-major storage order");
    if(res_dgamma_by_dphi.layout() != xt::layout_type::row_major)
          throw std::runtime_error("res_dgamma_by_dphi needs to be in row-major storage order");
    if(res_grad_gamma.layout() != xt::layout_type::row_major)
          throw std::runtime_error("res_grad_gamma needs to be in row-major storage order");
    if(res_grad_dgamma_by_dphi.layout() != xt::layout_type::row_major)
          throw std::runtime_error("res_grad_dgamma_by_dphi needs to be in row-major storage order");
    int num_points         = pointsx.size();
    int num_quad_points    = gamma.shape(0);
    double* gamma_j_ptr = &(gamma(0, 0));
    double* dgamma_j_by_dphi_ptr = &(dgamma_by_dphi(0, 0));
    double* res_dgamma_by_dphi_ptr = &(res_dgamma_by_dphi(0, 0));
    double* res_gamma_ptr = &(res_gamma(0, 0));
    double* res_grad_dgamma_by_dphi_ptr = &(res_grad_dgamma_by_dphi(0, 0));
    double* res_grad_gamma_ptr = &(res_grad_gamma(0, 0));
    for(int i = 0; i < num_points; i++) {
        Vec3dStd point_i = Vec3dStd(&(pointsx[i]), &(pointsy[i]), &(pointsz[i]));
        auto v_i   = Vec3dStd();
        auto vgrad_i = vector<Vec3dStd>{
                Vec3dStd(), Vec3dStd(), Vec3dStd()
            };
#pragma unroll
            for (int d = 0; d < 3; ++d) {
                v_i[d] = v(i, d);
                MYIF(derivs>0) {
#pragma unroll
                    for (int dd = 0; dd < 3; ++dd) {
                        vgrad_i[dd][d] = vgrad(i, dd, d);
                    }
                }
            }


        for (int j = 0; j < num_quad_points; ++j) {
            auto dgamma_j_by_dphi = Vec3d{ dgamma_j_by_dphi_ptr[3*j+0], dgamma_j_by_dphi_ptr[3*j+1], dgamma_j_by_dphi_ptr[3*j+2] };
            auto diff = point_i - Vec3dStd(gamma_j_ptr[3*j+0], gamma_j_ptr[3*j+1], gamma_j_ptr[3*j+2]);
            auto norm_diff_2 = normsq(diff);
            auto norm_diff_inv = rsqrt(norm_diff_2);
            auto norm_diff_inv_3 = norm_diff_inv * norm_diff_inv * norm_diff_inv;

            auto res_dgamma_by_dphi_add = v_i * norm_diff_inv;
            res_dgamma_by_dphi_ptr[3*j+0] += res_dgamma_by_dphi_add.x;
            res_dgamma_by_dphi_ptr[3*j+1] += res_dgamma_by_dphi_add.y;
            res_dgamma_by_dphi_ptr[3*j+2] += res_dgamma_by_dphi_add.z;

            auto vi_dot_dgamma_dphi_j = inner(v_i, dgamma_j_by_dphi);
            auto res_gamma_add = diff * (vi_dot_dgamma_dphi_j * norm_diff_inv_3);
            res_gamma_ptr[3*j+0] += res_gamma_add.x;
            res_gamma_ptr[3*j+1] += res_gamma_add.y;
            res_gamma_ptr[3*j+2] += res_gamma_add.z;

            MYIF(derivs>0) {
                auto norm_diff_inv_5 = norm_diff_inv_3 * norm_diff_inv * norm_diff_inv;
                auto res_grad_dgamma_by_dphi_add = Vec3dStd();
                auto res_grad_gamma_add = Vec3dStd();
#pragma unroll
                for(int k=0; k<3; k++){
                    res_grad_dgamma_by_dphi_add -= vgrad_i[k] * norm_diff_inv_3 * diff[k]  ;
                    res_grad_gamma_add -= diff * inner(vgrad_i[k], dgamma_j_by_dphi) * (3 * diff[k]) * norm_diff_inv_5;
                }

                res_grad_gamma_add.x += inner(vgrad_i[0], dgamma_j_by_dphi) * norm_diff_inv_3;
                res_grad_gamma_add.y += inner(vgrad_i[1], dgamma_j_by_dphi) * norm_diff_inv_3;
                res_grad_gamma_add.z += inner(vgrad_i[2], dgamma_j_by_dphi) * norm_diff_inv_3;

                res_grad_dgamma_by_dphi_ptr[3*j+0] += res_grad_dgamma_by_dphi_add.x;
                res_grad_dgamma_by_dphi_ptr[3*j+1] += res_grad_dgamma_by_dphi_add.y;
                res_grad_dgamma_by_dphi_ptr[3*j+2] += res_grad_dgamma_by_dphi_add.z;
                res_grad_gamma_ptr[3*j+0] += res_grad_gamma_add.x;
                res_grad_gamma_ptr[3*j+1] += res_grad_gamma_add.y;
                res_grad_gamma_ptr[3*j+2] += res_grad_gamma_add.z;
            }
        }
    }
}

#endif

#if defined(USE_XSIMD)
typedef Vec3dSimd Vec3dBatch;
inline double batch_sum(const simd_t& x) { return xsimd::reduce_add(x); }
#else
typedef Vec3dStd Vec3dBatch;
inline double batch_sum(double x) { return x; }
#endif

// Adjoint of the Hessian of B. With d = x_i - gamma_j, a = dgamma_by_dphi_j and
// K = d/|d|^3, the field is the sum over j of a x K. Writing D_k for the
// derivative along x_k, an adjoint H_kl (one vector per pair of derivative
// directions) contracts with the Hessian as
//     sum_kl H_kl . D_k D_l (a x K) = a . sum_kl (D_k D_l K) x H_kl.
// This kernel adds the derivatives of that scalar with respect to gamma_j and
// a to res_gamma and res_dgamma_by_dphi. Since D_k D_l is symmetric, only the
// part of vgradgrad symmetric in its two derivative indices contributes.
// vgradgrad is indexed like d2B_by_dXdX: (point, k, l, component of B).
template<class T>
void biot_savart_d2B_vjp_kernel(T& points, T& gamma, T& dgamma_by_dphi, T& vgradgrad, T& res_gamma, T& res_dgamma_by_dphi) {
    if(gamma.layout() != xt::layout_type::row_major || dgamma_by_dphi.layout() != xt::layout_type::row_major
            || res_gamma.layout() != xt::layout_type::row_major || res_dgamma_by_dphi.layout() != xt::layout_type::row_major)
        throw std::runtime_error("gamma, dgamma_by_dphi, res_gamma and res_dgamma_by_dphi need to be in row-major storage order");
    typedef decltype(Vec3dBatch::x) batch_t;
    constexpr int batch_size = sizeof(batch_t)/sizeof(double);
    int num_points = points.shape(0);
    int num_quad_points = gamma.shape(0);
    double* gamma_ptr = &(gamma(0, 0));
    double* dgamma_by_dphi_ptr = &(dgamma_by_dphi(0, 0));
    double* res_gamma_ptr = &(res_gamma(0, 0));
    double* res_dgamma_by_dphi_ptr = &(res_dgamma_by_dphi(0, 0));
    for(int i = 0; i < num_points; i += batch_size) {
        // buf[0] holds the points and buf[1..6] the symmetrised adjoint for
        // (k, l) = (0,0), (0,1), (0,2), (1,1), (1,2), (2,2). Lanes past the last
        // point repeat it with a zero adjoint, so they add nothing.
        alignas(batch_t) double buf[7][3][batch_size] = {};
        for(int lane = 0; lane < batch_size; lane++) {
            int p = std::min(i+lane, num_points-1);
            for(int c = 0; c < 3; c++) {
                buf[0][c][lane] = points(p, c);
                if(i+lane < num_points)
                    for(int k = 0, s = 1; k < 3; k++)
                        for(int l = k; l < 3; l++, s++)
                            buf[s][c][lane] = 0.5*(vgradgrad(p, k, l, c) + vgradgrad(p, l, k, c));
            }
        }
        Vec3dBatch point(buf[0][0], buf[0][1], buf[0][2]);
        Vec3dBatch H[3][3];
        for(int k = 0, s = 1; k < 3; k++)
            for(int l = k; l < 3; l++, s++)
                H[k][l] = H[l][k] = Vec3dBatch(buf[s][0], buf[s][1], buf[s][2]);
        // The two contractions of H that do not depend on d: its trace and
        // M_l = sum_k e_k x H_kl.
        Vec3dBatch trace = H[0][0] + H[1][1] + H[2][2];
        Vec3dBatch M[3];
        for(int l = 0; l < 3; l++)
            M[l] = cross(0, H[0][l]) + cross(1, H[1][l]) + cross(2, H[2][l]);

        for(int j = 0; j < num_quad_points; j++) {
            Vec3d a{dgamma_by_dphi_ptr[3*j+0], dgamma_by_dphi_ptr[3*j+1], dgamma_by_dphi_ptr[3*j+2]};
            Vec3dBatch d = point - Vec3d{gamma_ptr[3*j+0], gamma_ptr[3*j+1], gamma_ptr[3*j+2]};
            batch_t r_inv = rsqrt(normsq(d));
            batch_t r2_inv = r_inv*r_inv;
            batch_t r5_inv_3 = 3.*r2_inv*r2_inv*r_inv;
            batch_t r7_inv_15 = 5.*r5_inv_3*r2_inv;
            batch_t r9_inv_105 = 7.*r7_inv_15*r2_inv;

            // Hd_k = sum_l H_kl d_l, dHd = sum_kl H_kl d_k d_l, Md = sum_l M_l d_l = sum_k e_k x Hd_k
            Vec3dBatch Hd[3];
            for(int k = 0; k < 3; k++)
                Hd[k] = H[k][0]*d.x + H[k][1]*d.y + H[k][2]*d.z;
            Vec3dBatch dHd = Hd[0]*d.x + Hd[1]*d.y + Hd[2]*d.z;
            Vec3dBatch Md = cross(0, Hd[0]) + cross(1, Hd[1]) + cross(2, Hd[2]);
            Vec3dBatch a_x_d = cross(a, d);
            Vec3dBatch Hd_dot_axd(inner(Hd[0], a_x_d), inner(Hd[1], a_x_d), inner(Hd[2], a_x_d));
            Vec3dBatch a_dot_M(inner(a, M[0]), inner(a, M[1]), inner(a, M[2]));

            Vec3dBatch res_dgamma_by_dphi_add = cross(d, dHd)*r7_inv_15 - (cross(d, trace) + Md + Md)*r5_inv_3;
            Vec3dBatch res_gamma_add = d*(r9_inv_105*inner(dHd, a_x_d) - r7_inv_15*(inner(trace, a_x_d) + 2.*inner(a, Md)))
                - (Hd_dot_axd + Hd_dot_axd + cross(dHd, a))*r7_inv_15
                + (a_dot_M + a_dot_M + cross(trace, a))*r5_inv_3;
            for(int c = 0; c < 3; c++) {
                res_gamma_ptr[3*j+c] += batch_sum(res_gamma_add[c]);
                res_dgamma_by_dphi_ptr[3*j+c] += batch_sum(res_dgamma_by_dphi_add[c]);
            }
        }
    }
}
