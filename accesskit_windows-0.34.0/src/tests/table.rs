use accesskit::{
    ActionHandler, ActionRequest, ActivationHandler, Node, NodeId, Role, Tree, TreeId, TreeUpdate,
};
use windows::Win32::Foundation::E_INVALIDARG;

use super::*;

const WINDOW: NodeId = NodeId(0);
const TABLE: NodeId = NodeId(1);
const START_HEADER: NodeId = NodeId(2);
const TEXT_HEADER: NodeId = NodeId(3);
const CELL: NodeId = NodeId(4);
const ROW: NodeId = NodeId(5);
const CELL_IN_ROW: NodeId = NodeId(6);

struct NullActionHandler;

impl ActionHandler for NullActionHandler {
    fn do_action(&mut self, _request: ActionRequest) {}
}

struct TableActivationHandler;

impl ActivationHandler for TableActivationHandler {
    fn request_initial_tree(&mut self) -> Option<TreeUpdate> {
        let mut root = Node::new(Role::Window);
        root.set_children(vec![TABLE]);
        let mut table = Node::new(Role::Table);
        table.set_label("Lines");
        table.set_row_count(500);
        table.set_column_count(2);
        table.set_children(vec![START_HEADER, TEXT_HEADER, CELL, ROW]);
        let header = |label: &str, column| {
            let mut node = Node::new(Role::ColumnHeader);
            node.set_label(label);
            node.set_column_index(column);
            node
        };
        let mut cell = Node::new(Role::GridCell);
        cell.set_label("Hello");
        cell.set_row_index(41);
        cell.set_column_index(1);
        let mut row = Node::new(Role::Row);
        row.set_row_index(42);
        row.set_children(vec![CELL_IN_ROW]);
        let mut cell_in_row = Node::new(Role::Cell);
        cell_in_row.set_label("World");
        cell_in_row.set_column_index(1);
        Some(TreeUpdate {
            nodes: vec![
                (WINDOW, root),
                (TABLE, table),
                (START_HEADER, header("Start", 0)),
                (TEXT_HEADER, header("Text", 1)),
                (CELL, cell),
                (ROW, row),
                (CELL_IN_ROW, cell_in_row),
            ],
            tree: Some(Tree::new(WINDOW)),
            tree_id: TreeId::ROOT,
            focus: CELL,
        })
    }
}

pub(super) fn names(elements: &IUIAutomationElementArray) -> Result<Vec<String>> {
    (0..unsafe { elements.Length() }?)
        .map(|index| {
            let name = unsafe { elements.GetElement(index)?.CurrentName() }?;
            Ok(name.to_string())
        })
        .collect()
}

#[test]
fn a_cell_is_found_by_its_place_and_knows_its_header() -> Result<()> {
    scope(
        "Table test",
        TableActivationHandler,
        NullActionHandler,
        |s| unsafe {
            let root = s.uia.ElementFromHandle(s.window.0)?;
            let is_table = s.uia.CreatePropertyCondition(
                UIA_ControlTypePropertyId,
                &UIA_TableControlTypeId.0.into(),
            )?;
            let table = root.FindFirst(TreeScope_Descendants, &is_table)?;

            let grid: IUIAutomationGridPattern = table.GetCurrentPatternAs(UIA_GridPatternId)?;
            assert_eq!(grid.CurrentRowCount()?, 500);
            assert_eq!(grid.CurrentColumnCount()?, 2);
            assert!(grid.GetItem(7, 1).is_err_and(|error| error.code().is_ok()));
            assert!(
                grid.GetItem(500, 0)
                    .is_err_and(|error| error.code() == E_INVALIDARG)
            );

            let headers: IUIAutomationTablePattern =
                table.GetCurrentPatternAs(UIA_TablePatternId)?;
            assert_eq!(
                names(&headers.GetCurrentColumnHeaders()?)?,
                ["Start", "Text"]
            );

            for (row, name) in [(41, "Hello"), (42, "World")] {
                let cell = grid.GetItem(row, 1)?;
                assert_eq!(cell.CurrentName()?.to_string(), name);
                let place: IUIAutomationGridItemPattern =
                    cell.GetCurrentPatternAs(UIA_GridItemPatternId)?;
                assert_eq!((place.CurrentRow()?, place.CurrentColumn()?), (row, 1));
                let container = place.CurrentContainingGrid()?;
                assert_eq!(container.CurrentName()?.to_string(), "Lines");
                let item: IUIAutomationTableItemPattern =
                    cell.GetCurrentPatternAs(UIA_TableItemPatternId)?;
                assert_eq!(names(&item.GetCurrentColumnHeaderItems()?)?, ["Text"]);
            }
            Ok(())
        },
    )
}
