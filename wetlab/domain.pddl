; Wet lab: two manipulators ride one rail; each serves the MiV incubators on its own side.
; An incubator stimulates its cells. A manipulator changes media, replaces cells, and moves cells to the
; next incubator. Pick and place is the
; motion-level detail inside replace-cells and transfer-cells. Durations are set in the problem's :init.
;
; Incubators have roles. A culture (a batch of cells) sits in one incubator. A step belongs to a culture,
; has a kind and needs a role, and runs in the incubator that holds the culture and has that role.
; A step waits for up to three steps (pre1..pre3), of its own culture or of any other culture on either
; side, and starts only when they are done. Unused slots name the dummy step s0, which starts done, so the
; slots are static facts and grounding stays one action per step. An incubator is occupied while it
; stimulates, while a manipulator works on it, and while cells leave or enter it.
(define (domain wet-lab)
  (:requirements :typing :durative-actions :fluents)
  (:types manipulator incubator slot culture step role)
  (:predicates
    (at ?m - manipulator ?s - slot)           ; where a manipulator's carriage is on the rail
    (reach ?m - manipulator ?i - incubator)   ; the incubators on a manipulator's side
    (sited ?i - incubator ?s - slot)          ; the rail slot an incubator faces
    (has-role ?i - incubator ?r - role)
    (next ?i ?j - incubator)                  ; cells may be moved from ?i to ?j
    (in ?c - culture ?i - incubator)
    (step-of ?t - step ?c - culture)
    (needs ?t - step ?r - role)
    (is-media ?t - step)
    (is-replace ?t - step)
    (is-stim ?t - step)
    (pre1 ?p - step ?t - step) (pre2 ?p - step ?t - step) (pre3 ?p - step ?t - step)
    (done ?t - step))
  (:functions (travel ?a ?b - slot) (media-time) (replace-time) (stim-time) (transfer-time))

  (:durative-action move
    :parameters (?m - manipulator ?a ?b - slot)
    :duration (= ?duration (travel ?a ?b))
    :condition (at start (at ?m ?a))
    :effect (and (at start (not (at ?m ?a))) (at end (at ?m ?b))))

  (:durative-action change-media
    :parameters (?m - manipulator ?i - incubator ?s - slot ?c - culture ?t ?p1 ?p2 ?p3 - step ?r - role)
    :duration (= ?duration (media-time))
    :condition (and (at start (at ?m ?s)) (at start (reach ?m ?i)) (at start (sited ?i ?s))
                    (at start (has-role ?i ?r)) (at start (in ?c ?i))
                    (at start (step-of ?t ?c)) (at start (is-media ?t)) (at start (needs ?t ?r))
                    (at start (pre1 ?p1 ?t)) (at start (pre2 ?p2 ?t)) (at start (pre3 ?p3 ?t))
                    (at start (done ?p1)) (at start (done ?p2)) (at start (done ?p3)))
    :effect (at end (done ?t)))

  (:durative-action replace-cells
    :parameters (?m - manipulator ?i - incubator ?s - slot ?c - culture ?t ?p1 ?p2 ?p3 - step ?r - role)
    :duration (= ?duration (replace-time))
    :condition (and (at start (at ?m ?s)) (at start (reach ?m ?i)) (at start (sited ?i ?s))
                    (at start (has-role ?i ?r)) (at start (in ?c ?i))
                    (at start (step-of ?t ?c)) (at start (is-replace ?t)) (at start (needs ?t ?r))
                    (at start (pre1 ?p1 ?t)) (at start (pre2 ?p2 ?t)) (at start (pre3 ?p3 ?t))
                    (at start (done ?p1)) (at start (done ?p2)) (at start (done ?p3)))
    :effect (at end (done ?t)))

  (:durative-action stimulate
    :parameters (?i - incubator ?c - culture ?t ?p1 ?p2 ?p3 - step ?r - role)
    :duration (= ?duration (stim-time))
    :condition (and (at start (has-role ?i ?r)) (at start (in ?c ?i))
                    (at start (step-of ?t ?c)) (at start (is-stim ?t)) (at start (needs ?t ?r))
                    (at start (pre1 ?p1 ?t)) (at start (pre2 ?p2 ?t)) (at start (pre3 ?p3 ?t))
                    (at start (done ?p1)) (at start (done ?p2)) (at start (done ?p3)))
    :effect (at end (done ?t)))

  (:durative-action transfer-cells
    :parameters (?m - manipulator ?c - culture ?i ?j - incubator ?a ?b - slot)
    :duration (= ?duration (+ (transfer-time) (travel ?a ?b)))
    :condition (and (at start (at ?m ?a)) (at start (reach ?m ?i)) (at start (reach ?m ?j))
                    (at start (sited ?i ?a)) (at start (sited ?j ?b)) (at start (next ?i ?j))
                    (at start (in ?c ?i)))
    :effect (and (at start (not (at ?m ?a))) (at start (not (in ?c ?i)))
                 (at end (at ?m ?b)) (at end (in ?c ?j)))))
