import os
import numpy as np
import matplotlib.pyplot as plt
from acados_template import AcadosModel, AcadosOcp, AcadosOcpSolver
from casadi import SX, vertcat, cos, sin, tan

np.set_printoptions(suppress=True)

# TODO(Brad): would be nice if this was a constant somewhere
T_IDXS = np.array([0.0, 0.03703704, 0.14814815, 0.33333333, 0.59259259, 0.92592593, 1.33333333, 1.81481481, 2.37037037, 3.0])


def create_model():
    model = AcadosModel()
    model.name = "bicycle_model"
    # Define parameters
    # TODO(Brad): would be nice if this was a constant somewhere
    L = 0.46  # Wheelbase in meters

    # Differential states
    x = SX.sym("x")  # Longitudinal position
    y = SX.sym("y")  # Lateral position
    theta = SX.sym("theta")  # Heading angle
    v = SX.sym("v")  # Linear velocity
    phi = SX.sym("phi")  # Steering angle
    state = vertcat(x, y, theta, v, phi)

    # xdot
    x_dot = SX.sym("x_dot")
    y_dot = SX.sym("y_dot")
    theta_dot = SX.sym("theta_dot")
    v_dot = SX.sym("v_dot")
    phi_dot = SX.sym("phi_dot")

    model.xdot = vertcat(x_dot, y_dot, theta_dot, v_dot, phi_dot)

    # Control inputs
    a = SX.sym("a")  # Acceleration
    phi_rate = SX.sym("phi_rate")  # Steering rate change
    control = vertcat(a, phi_rate)

    # Model equations
    f_expl = vertcat(
        v * cos(theta),  # dx
        v * sin(theta),  # dy
        (v / L) * tan(phi),  # d theta
        a,  # v
        phi_rate,  # axle
    )

    model.x = state
    model.u = control
    model.f_impl_expr = model.xdot - f_expl
    model.f_expl_expr = f_expl

    return model


def gen_ocp_solver(model: AcadosModel, N=10, T=3, build_dir=None, use_cache=True, verbose=False):
    # Create an Acados OCP object
    ocp = AcadosOcp()
    ocp.model = model
    json_file = "acados_ocp.json"
    if build_dir:
        ocp.code_export_directory = os.path.join(build_dir, "c_generated_code")
        json_file = os.path.join(build_dir, "acados_ocp.json")

    generate = True
    build = True
    if use_cache and os.path.exists(json_file) and os.path.exists(ocp.code_export_directory):
        generate = False
        build = False

    # Set dimensions
    ocp.solver_options.N_horizon = N
    ocp.solver_options.tf = T
    if T_IDXS is not None:
        ocp.solver_options.shooting_nodes = T_IDXS[: N + 1]

    # Set cost function
    ocp.cost.cost_type = "LINEAR_LS"
    ocp.cost.cost_type_e = "LINEAR_LS"

    # Setup cost matrices
    nx = ocp.model.x.size()[0]
    nu = ocp.model.u.size()[0]
    ny = nx + nu  # number of outputs in cost function

    # (Brad): these work well for a point target
    Q = np.diag([1e4, 1e4, 1e-4, 1e-4, 1e-4])  # x, y, theta, v, phi
    R = np.diag([1e4, 1e4])  # a, dphi
    QR = np.block([[Q, np.zeros((nx, nu))], [np.zeros((nu, nx)), R]])
    ocp.cost.W = QR
    ocp.cost.W_e = 1e4 * Q

    # # (Brad): these seem to work well for paths
    # Q = np.diag([1e4, 1e4, 1e-4, 1e-4, 1e-4])  # x, y, theta, v, phi
    # R = np.diag([1e2, 1e2])  # a, dphi
    # QR = np.block([[Q, np.zeros((nx, nu))], [np.zeros((nu, nx)), R]])
    # ocp.cost.W = QR
    # ocp.cost.W_e = Q

    ocp.cost.Vx = np.zeros((ny, nx))
    ocp.cost.Vx[:nx, :nx] = np.eye(nx)
    ocp.cost.Vu = np.zeros((ny, nu))
    ocp.cost.Vu[nx:, :] = np.eye(nu)
    ocp.cost.Vx_e = np.eye(nx)

    # yref - placeholders
    ocp.cost.yref = np.zeros(ny)
    ocp.cost.yref_e = np.zeros(nx)

    # Constraints - control
    ocp.constraints.idxbu = np.array([0, 1])
    ocp.constraints.lbu = np.array([-3.0, -1.0])
    ocp.constraints.ubu = np.array([1.0, 1.0])  # Maximum inputs (acceleration, steering rate)

    # Constraints - state
    ocp.constraints.idxbx = np.array([3, 4])  # v, phi
    ocp.constraints.lbx = np.array([0, -np.radians(20)])
    ocp.constraints.ubx = np.array([2.5, np.radians(20)])

    # placeholder for initial conditions
    ocp.constraints.x0 = np.array([0, 0, 0, 0, 0])  # Initial condition

    # Solver options
    ocp.solver_options.qp_solver = "PARTIAL_CONDENSING_HPIPM"
    ocp.solver_options.hessian_approx = "GAUSS_NEWTON"
    ocp.solver_options.integrator_type = "ERK"
    ocp.solver_options.nlp_solver_type = "SQP_RTI"  # or "SQP_RTI"
    ocp.solver_options.qp_solver_iter_max = 5

    # Create OCP solver
    solver = AcadosOcpSolver(ocp, json_file=json_file, generate=generate, build=build, verbose=verbose)

    return solver


class MPC:
    def __init__(self, N=9, T=3, build_dir=None):
        self.model = create_model()
        self.N = N
        self.T = T

        self.nx = self.model.x.size()[0]
        self.nu = self.model.u.size()[0]
        self.ny = self.nx + self.nu

        self.solver = gen_ocp_solver(self.model, N=self.N, T=self.T, build_dir=build_dir)

    # TODO(Brad): should this actually accept an x0?
    def reset(self, x0=None):
        if x0 is None:
            x0 = np.zeros(self.nx)
        self.yref = np.zeros((self.N + 1, self.ny))
        for i in range(self.N):
            self.solver.cost_set(i, "yref", self.yref[i])
        self.solver.cost_set(self.N, "yref", self.yref[self.N][: self.nx])

        # TODO(Brad): maybe we don't need this?
        for i in range(self.N + 1):
            self.solver.set(i, "x", np.zeros(self.nx))
        self.solver.constraints_set(0, "lbx", x0)
        self.solver.constraints_set(0, "ubx", x0)
        self.solver.solve()

    def run_w_tp(self, x0, target_x, target_y, target_theta=0):
        self.solver.constraints_set(0, "lbx", x0)
        self.solver.constraints_set(0, "ubx", x0)

        # only set terminal state
        self.solver.cost_set(self.N, "yref", np.array([target_x, target_y, target_theta, 0, 0]))

        status = self.solver.solve()

        # pull out solution
        x_sol = np.zeros((self.N + 1, self.nx))
        for i in range(self.N + 1):
            print(i, self.solver.get(i, "x"))
            x_sol[i] = self.solver.get(i, "x")

        u_sol = np.zeros((self.N, self.nu))
        for i in range(self.N):
            u_sol[i] = self.solver.get(i, "u")

        return status, self.solver.get_cost(), x_sol, u_sol

    def run(self, x0, x_pts, y_pts):
        self.solver.constraints_set(0, "lbx", x0)
        self.solver.constraints_set(0, "ubx", x0)

        # only set terminal state
        for i in range(self.N):
            self.solver.cost_set(i, "yref", np.array([x_pts[i], y_pts[i], 0, 0, 0, 0, 0]))
        self.solver.cost_set(self.N, "yref", np.array([x_pts[self.N], y_pts[self.N], 0, 0, 0]))

        status = self.solver.solve()

        # pull out solution
        x_sol = np.zeros((self.N + 1, self.nx))
        for i in range(self.N + 1):
            x_sol[i] = self.solver.get(i, "x")

        u_sol = np.zeros((self.N, self.nu))
        for i in range(self.N):
            u_sol[i] = self.solver.get(i, "u")

        return status, self.solver.get_cost(), x_sol, u_sol
