use brain::{
    Brain, Command,
    cortex::Reflex,
    planning::{Operator, Plan, Problem},
};
use serde_json::json;
fn puzzle() -> Problem {
    serde_json::from_value(json!({"start":["seed","water"],"goal":["bloom"],"avoid":["seed"],
        "actions":[
            {"name":"buy","remove":["seed"],"add":["bloom"],"cost":7},
            {"name":"plant","requires":["seed"],"remove":["seed"],"add":["soil"]},
            {"name":"irrigate","requires":["water","soil"],"unless":["seed"],"add":["sprout"],"remove":["water"],"cost":2},
            {"name":"sunlight","requires":["sprout"],"add":["bloom"]},
            {"name":"waste","remove":["water"]},
            {"name":"repeat","add":["seed"],"remove":["soil"]}
        ]})).unwrap()
}
#[test]
fn minimum_cost_plan_replays() {
    let p = puzzle();
    let Plan::Optimal { cost, steps, .. } = p.solve(256).unwrap() else {
        panic!()
    };
    assert_eq!(steps, ["plant", "irrigate", "sunlight"]);
    assert_eq!(cost, 4);
    assert_eq!(p.verify(&steps).unwrap(), cost);
    assert!(p.verify(&steps[1..]).is_err());
    assert!(p.verify(&steps[..2]).is_err());
    let mut b = Brain::default();
    let result = b
        .execute(
            Command::Plan {
                problem: Box::new(p),
            },
            &Reflex,
        )
        .unwrap();
    assert_eq!(result.plan.unwrap(), puzzle().solve(256).unwrap());
    assert!(b.memory.working.is_empty());
}
#[test]
fn exhausted_budget_is_distinct_from_an_impossibility_proof() {
    let mut p = puzzle();
    assert!(matches!(p.solve(1).unwrap(), Plan::BudgetExhausted { .. }));
    p.goal.push("moon".into());
    assert!(matches!(p.solve(256).unwrap(), Plan::Impossible { .. }));
    p.start.push("moon".into());
    p.avoid.push("moon".into());
    assert!(p.solve(256).is_err());
    let mut p = puzzle();
    p.actions[0].cost = 0;
    assert!(p.solve(40).is_err());
    let mut p = puzzle();
    p.actions.push(p.actions[0].clone());
    assert!(p.solve(40).is_err());
    let mut p = puzzle();
    p.actions[0].remove.push("bloom".into());
    assert!(p.solve(40).is_err());
}

#[test]
fn optimal_cost_matches_all_pairs_shortest_paths_on_256_graphs() {
    let inf = 1_000_000;
    let mut seed = 3412_u64;
    for _ in 0..256 {
        let mut cost = [[inf; 6]; 6];
        let mut actions = vec![];
        for (i, row) in cost.iter_mut().enumerate() {
            for (j, d) in row.iter_mut().enumerate() {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                if i == j {
                    *d = 0;
                    continue;
                }
                if seed >> 60 < 10 {
                    continue;
                }
                *d = 1 + ((seed >> 30) % 9) as u32;
                actions.push(Operator {
                    name: format!("step{i}-{j}"),
                    requires: vec![i.to_string()],
                    unless: vec![],
                    remove: vec![i.to_string()],
                    add: vec![j.to_string()],
                    cost: *d,
                });
            }
        }
        for k in 0..6 {
            for i in 0..6 {
                for j in 0..6 {
                    cost[i][j] = cost[i][j].min(cost[i][k] + cost[k][j]);
                }
            }
        }
        for (i, row) in cost.iter().enumerate() {
            for (j, d) in row.iter().enumerate() {
                let p = Problem {
                    start: vec![i.to_string()],
                    goal: vec![j.to_string()],
                    avoid: vec![],
                    actions: actions.clone(),
                };
                match p.solve(64).unwrap() {
                    Plan::Optimal { cost, .. } => assert_eq!(cost, u64::from(*d)),
                    Plan::Impossible { .. } => assert_eq!(*d, inf),
                    Plan::BudgetExhausted { .. } => panic!(),
                }
            }
        }
    }
}

#[test]
fn direct_english_routes_dont_teleport_or_discard_conditions() {
    use brain::{Stimulus, planning::route_problem, reason::Router};
    let request = "Plan puzzle: Start at the library. The goal is the tower. The allowed actions are walk from the library to the plaza for 2, walk from the plaza to the tower for 3, or take the direct path from library to tower for 8. Each move leaves the previous place. Which route is cheapest?";
    let agent = Router {
        fast: Box::new(Reflex),
        deep: None,
    };
    let t = Brain::default()
        .perceive(Stimulus::parse(request), &agent)
        .unwrap();
    assert_eq!(t.source, "route");
    let audit = t.audit.unwrap();
    assert_eq!(audit.calls, 0);
    assert!(t.reply.contains("Minimum cost 5"));
    let p = audit.translation.unwrap();
    assert!(p.verify(&[p.actions[1].name.clone()]).is_err());
    let p = route_problem(
        "Plan puzzle: Start at A, reach B. Routes: from B to A for 2; go from A to C for 3.",
    )
    .unwrap();
    assert!(matches!(p.solve(8).unwrap(), Plan::Impossible { .. }));
    assert!(route_problem(&request.replace("for 2", "for 2 if open")).is_none());
    assert!(route_problem(&request.replace("for 2", "for 0")).is_none());
    assert!(route_problem(&request.replace("cheapest", "shortest")).is_none());
}
