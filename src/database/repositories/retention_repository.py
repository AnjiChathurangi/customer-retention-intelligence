from sqlalchemy import select, insert

from sqlalchemy.orm import Session

from src.database.models import (
    RetentionCampaign,
    RetentionAction,
    RetentionOutcome,
)


class RetentionRepository:

    """Database operations for retention campaigns."""

    def __init__(self, session: Session):

        self.session = session


    def create_campaign(self, **values):

        campaign = RetentionCampaign(**values)

        self.session.add(campaign)

        self.session.flush()

        return campaign


    def get_campaign(self, campaign_id):

        return self.session.get(
            RetentionCampaign,
            campaign_id,
        )


    def get_campaigns(self):

        statement = (

            select(RetentionCampaign)

            .order_by(
                RetentionCampaign.id.desc()
            )
        )

        return list(
            self.session.scalars(statement)
        )


    def bulk_create_actions(self, records):

        if not records:

            return 0

        self.session.execute(

            insert(RetentionAction),

            records,
        )

        return len(records)


    def get_campaign_actions(self, campaign_id):

        statement = (

            select(RetentionAction)

            .where(

                RetentionAction.campaign_id
                == campaign_id
            )

            .order_by(
                RetentionAction.priority_rank
            )
        )

        return list(
            self.session.scalars(statement)
        )


    def get_action(self, action_id):

        return self.session.get(
            RetentionAction,
            action_id,
        )


    def record_outcome(self, **values):

        outcome = RetentionOutcome(**values)

        self.session.add(outcome)

        self.session.flush()

        return outcome